#!/usr/bin/env bash
# One per-deck exploitation round: self-play -> store -> PG (D31 recipe) -> screen.
#
# Per-deck is deliberate: a shared multi-deck PG step has cross-deck interference
# (failures/004). D31 recipe = whole-game batches + KL anchor; do NOT fall back to
# the old lr 3e-5 / 1-epoch settings (they are a different, noisier update).
#
# Usage:
#   bash kaggle/grids/run_single_deck_rl.sh <deck> <tag> <teacher-ckpt> <seed-start> [seed-count] [eval-seed-start] [eval-seeds]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY="${PY:-python}"
DECK="${1:?deck}"; TAG="${2:?tag}"; TEACHER="${3:?teacher}"; SEED_START="${4:?seed start}"
SEED_COUNT="${5:-100}"; EVAL_SEED_START="${6:-0}"; EVAL_SEEDS="${7:-20}"
WORKERS="${WORKERS:-10}"; EPOCHS="${EPOCHS:-2}"; LR="${LR:-2e-5}"
BATCH_GAMES="${BATCH_GAMES:-50}"; ANCHOR="${ANCHOR:-0.2}"
# A2: keep the identity branch when the teacher/base checkpoint has it (0 = legacy).
ID_BUCKETS="${ID_BUCKETS:-0}"; ID_EMB_DIM="${ID_EMB_DIM:-32}"

echo "=== $(date -Is) collect $DECK ($SEED_COUNT seeds, teacher=$TEACHER)"
"$PY" -m train.collect --deck "$DECK" --all-opponents \
  --seed-start "$SEED_START" --seed-count "$SEED_COUNT" --workers "$WORKERS" \
  --teacher-spec "neural:${TEACHER}#t=1.0" --tag "${TAG}_${DECK}" --format compact --no-privileged-state

echo "=== $(date -Is) store + PG for $DECK (gb=$BATCH_GAMES, lr=$LR, anchor=$ANCHOR)"
"$PY" -m scripts.datafirst_bc_store --replays "data/replays/${TAG}_${DECK}" \
  --store-cache "data/store/${TAG}_${DECK}.pt" --val-every 10 \
  --report "reports/train/${TAG}_${DECK}_store.json"
"$PY" -m scripts.datafirst_bc_train --store-cache "data/store/${TAG}_${DECK}.pt" --init-from "$TEACHER" \
  --d-model 256 --epochs "$EPOCHS" --lr "$LR" --batch-size 256 --threads 10 --seed 0 \
  --batch-games "$BATCH_GAMES" --batch-samples-cap 8192 --pg-anchor-kl "$ANCHOR" \
  --id-buckets "$ID_BUCKETS" --id-emb-dim "$ID_EMB_DIM" \
  --loss pg --pg-entropy 0.01 --grad-clip 1.0 \
  --out "data/checkpoints/${TAG}_${DECK}.pt" --report "reports/train/${TAG}_${DECK}.json"

echo "=== $(date -Is) screen $DECK on seeds $EVAL_SEED_START+ ($EVAL_SEEDS seeds)"
"$PY" -m scripts.eval_protocol --contestant "neural:data/checkpoints/${TAG}_${DECK}.pt" \
  --contestant-deck "$DECK" --seeds "$EVAL_SEEDS" --seed-start "$EVAL_SEED_START" --workers "$WORKERS" --strict-ci \
  --baseline "expert:${DECK}" --tag "${TAG}_${DECK}"
echo "=== $(date -Is) done (40 seeds x 2 disjoint sets is the D32 certification step)"
