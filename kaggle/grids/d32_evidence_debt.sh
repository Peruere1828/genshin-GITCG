#!/usr/bin/env bash
# D32 evidence debt: second disjoint 1,600-pair set for the provisional PASS decks,
# and 2x1,600 for ungeo (which was only ever certified at 800 pairs).
#
# Each run is idempotent: eval_protocol streams rows to data/eval/<tag>.jsonl and
# resumes, so re-running after an interruption continues where it stopped.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY="${PY:-/home/ubuntuaaa/miniconda3/envs/gitcg/bin/python}"
W="${W:-10}"

run() {  # <tag> <ckpt> <deck> <seed-start>
  echo "=== $(date -Is) $1 ($3, seeds $4+, ${W}w)"
  OMP_NUM_THREADS=1 "$PY" -m scripts.eval_protocol \
    --contestant "neural:$2" --contestant-deck "$3" \
    --seeds 40 --seed-start "$4" --workers "$W" --strict-ci \
    --baseline "expert:$3" --tag "$1" 2>&1 | grep -E "pooled=|gates:|paired vs baseline" || true
}

# dvalin: second set (first was seeds 10300-10339)
run cert_r7_gb50_s10600 data/checkpoints/r7_gb50_lr2e5_e2_s0.pt dvalin_bonk 10600
# shenhe: second set (first was seeds 10500-10539)
run cert_shenhe2_s10700 data/checkpoints/rl_shenhe2_shenhe_double_swirl.pt shenhe_double_swirl 10700
# ungeo: two fresh 1,600-pair sets (historic arm was only 800 pairs)
run cert_ungeo3_s10800 data/checkpoints/rl_ungeo3_unyielding_geo.pt unyielding_geo 10800
run cert_ungeo3_s10900 data/checkpoints/rl_ungeo3_unyielding_geo.pt unyielding_geo 10900

echo "=== $(date -Is) D32 debt done"
