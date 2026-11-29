"""Data-first BC trainer over a prebuilt compact tensor store (PLAN D23).

A thin wrapper around the compact ``Store`` / ``train`` / ``evaluate`` primitives
from ``scripts.train_bc_scale`` (imported read-only) that adds the knobs the
data-first scale runs actually need:

* **bounded, reproducible sub-sampling** — ``--train-limit`` draws a seeded random
  subset so a size axis is comparable and a 3e5-sample SA store can train in
  minutes rather than hours;
* **bounded validation** — the stock loop re-scores the *full* holdout every epoch
  (~3.7e4 samples on the reused SA store), which dominates wall time; here the
  holdout is itself capped (``--val-limit``) so the curve/accuracy is still
  measured but training is not val-bound.

Policy targets: ``--loss ce`` (behaviour cloning) or ``--loss pg`` (REINFORCE with
the value head as baseline on self-play data; D31 recipe).

Checkpoints are byte-compatible with the ``neural:<ckpt>`` policy spec (saved via
``CVPN.save`` with the encoder config) so they plug straight into
``scripts.eval_protocol``.

Usage::

    python -m scripts.datafirst_bc_train --store-cache data/store/sa_all.pt \\
        --d-model 256 --epochs 15 --train-limit 80000 --val-limit 8000 \\
        --out data/checkpoints/dfbc_sa_d256.pt \\
        --report reports/train/dfbc_sa_d256.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from common.lock import load_engine_lock, runtime_metadata
from common.paths import ensure_dir
from envs.observation import default_encoder
from reps.observation_encoder import TokenObservationEncoder, definition_feature_indices
from train.model import (
    CVPN,
    TransformerCVPN,
    config_for_encoder,
    load_state_dict_compatible,
    transformer_config_for_encoder,
    zero_init_identity_branch,
)
from scripts.train_bc_scale import Config, store_history_flag, train, with_history_flag


def _subsample(store, limit: int | None, seed: int):
    if limit is None or limit >= len(store):
        return store, len(store)
    perm = list(range(len(store)))
    random.Random(seed).shuffle(perm)
    return store.subset(perm[:limit]), limit


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store-cache", required=True)
    p.add_argument("--arch", choices=["cvpn", "transformer"], default="cvpn")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--id-buckets", type=int, default=0,
                   help="A2: learned card/entity identity embeddings (0 = historical "
                        "architecture, which is what every pre-A2 checkpoint expects)")
    p.add_argument("--id-emb-dim", type=int, default=32)
    p.add_argument("--id-zero-init", action="store_true",
                   help="A2 fine-tune: start the identity branch as a no-op so a pre-A2 "
                        "--init-from checkpoint begins bit-identical to its old outputs")
    p.add_argument("--privileged", dest="privileged", action="store_true", default=None,
                   help="D30: train the value head on the god's-eye privileged state "
                        "(critic only). Default: auto-enable when the store carries "
                        "privileged vectors")
    p.add_argument("--no-privileged", dest="privileged", action="store_false",
                   help="force a public-only critic even if the store carries privileged state")
    p.add_argument("--privileged-dropout", type=float, default=0.1,
                   help="probability of using the learned null privileged embedding per sample")
    p.add_argument("--privileged-mode", choices=["histogram", "structured"], default=None,
                   help="critic-only privileged input: 'histogram' (historical 1,022-dim god's-eye "
                        "dump) or 'structured' (41-dim threat/burst/group vector, P2). Default: "
                        "whatever the store pinned; the store width must match the mode.")
    p.add_argument("--history-branch", action="store_true",
                   help="pool the encoder's history token rows separately and add them through a "
                        "zero-initialised projection. Without it the public mean-pool ignores "
                        "history rows; the historical all-token mean-pool diluted a warm-started "
                        "policy (measured val_acc 0.871 -> 0.368 on dvalin_bonk)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--val-limit", type=int, default=8000)
    p.add_argument("--loss", choices=["ce", "pg"], default="ce",
                   help="policy target: ce = behaviour cloning (default), pg = REINFORCE with value baseline")
    p.add_argument("--value-loss", choices=["mse", "brier", "bce"], default="mse",
                   help="episode-outcome loss for the value head (H3 calibration)")
    p.add_argument("--value-activation", choices=["identity", "sigmoid"], default="identity",
                   help="value head activation stored in the checkpoint (sigmoid = probability head)")
    p.add_argument("--value-smooth", type=float, default=0.0, help="label smoothing for the value target")
    p.add_argument("--pg-entropy", type=float, default=0.01, help="entropy bonus for --loss pg")
    p.add_argument(
        "--batch-games", type=int, default=0,
        help="train on whole-game batches of >= N games (0 = historical sample "
             "batches). The PG advantage is dominated by which games land in a "
             "256-sample batch (~5 games); see docs/failures/010.",
    )
    p.add_argument(
        "--batch-samples-cap", type=int, default=8192,
        help="memory cap for one game-level batch (a game is never split)",
    )
    p.add_argument(
        "--pg-anchor-kl", type=float, default=0.0,
        help="KL penalty to the warm-started policy (variance reducer for 1-epoch PG; "
             "0 = off). Measured motivation: the same PG round moves +0.015 / -0.128 "
             "between seeds, which buries a 2-3pp effect.",
    )
    p.add_argument("--grad-clip", type=float, default=0.0, help="gradient norm clip (PG rounds use 1.0)")
    p.add_argument(
        "--pg-gae-lambda", type=float, default=-1.0,
        help="GAE(λ) inside the episode for --loss pg (M5/E4); -1 = off (terminal "
             "return). λ=1 reproduces the historical advantage exactly. Requires "
             "--batch-games > 0.",
    )
    p.add_argument(
        "--critic-only", action="store_true",
        help="fit only the value head (policy frozen) on a BC store: the separately "
             "calibrated critic a GAE round needs (W1-B, PLAYBOOK §7.9)",
    )
    p.add_argument(
        "--freeze-critic", action="store_true",
        help="during --loss pg do not update the value head (use a separately fitted "
             "critic so the PG baseline stays calibrated)",
    )
    p.add_argument("--no-pg-advantage-norm", action="store_true",
                   help="disable per-batch advantage normalisation for --loss pg")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--save-best", action="store_true",
                   help="save the best-validation checkpoint in addition to the last epoch")
    p.add_argument("--select-metric", choices=["val_ce", "val_acc", "val_value"], default="val_ce",
                   help="validation metric for --save-best (lower val_ce/val_value, higher val_acc)")
    p.add_argument("--best-out", default=None,
                   help="best checkpoint path (default: <out>.best.pt)")
    p.add_argument("--init-from", default=None,
                   help="initialize the weights from a checkpoint (continued training / PG rounds); "
                        "the architecture must match (same --arch / --d-model / head config)")
    p.add_argument("--allow-history-mismatch", action="store_true",
                   help="allow --init-from to disagree with the store about the history "
                        "channel (the model would be trained on a different input format "
                        "than it was trained on); off by default")
    p.add_argument("--out", required=True)
    p.add_argument("--report", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads:
        torch.set_num_threads(int(args.threads))
    # P0: seed *before* constructing the model. Historically the model was built
    # here and train() seeded torch only afterwards, so two runs with the same
    # --seed started from different random weights (A2/A0 comparisons were
    # contaminated by init variance).
    torch.manual_seed(int(args.seed))
    t0 = time.perf_counter()
    payload = torch.load(args.store_cache, map_location="cpu", weights_only=False)
    train_full, val_full, meta = payload["train"], payload["val"], payload["meta"]

    # P0 parity: prefer the encoder pinned in the store meta, and refuse an
    # identity-embedding run over a corpus whose definition ids were lost to
    # float16 (the A2 failure mode).
    encoder = default_encoder()
    if meta.get("encoder_config"):
        encoder = TokenObservationEncoder.from_dict(meta["encoder_config"])
    if args.privileged_mode and str(encoder.config.privileged_mode) != args.privileged_mode:
        # P2: rebuild the encoder in the requested privileged mode. The store must
        # have been collected with the same mode (its width is checked below), so
        # this is an explicit opt-in, never a silent conversion.
        config = asdict(encoder.config)
        config["privileged_mode"] = args.privileged_mode
        encoder = TokenObservationEncoder.from_dict(config)
    expected_indices = [int(v) for v in definition_feature_indices()]
    stored_indices = meta.get("definition_indices")
    if stored_indices is not None and [int(v) for v in stored_indices] != expected_indices:
        raise SystemExit(
            f"store definition columns {stored_indices} do not match the current encoder "
            f"{expected_indices}; rebuild the store or pin the old encoder layout"
        )
    if len(train_full) and train_full.tokens[0].shape[-1] != encoder.token_dim:
        raise SystemExit(
            f"store token_dim={train_full.tokens[0].shape[-1]} != encoder.token_dim="
            f"{encoder.token_dim}; wrong encoder/config or store"
        )
    if len(train_full) and train_full.options[0].shape[-1] != encoder.option_dim:
        raise SystemExit(
            f"store option_dim={train_full.options[0].shape[-1]} != encoder.option_dim="
            f"{encoder.option_dim}; wrong encoder/config or store"
        )
    n_events = int(meta.get("events", len(train_full) + len(val_full)))
    n_definition_ids = int(meta.get("definition_ids_present", 0))
    if args.id_buckets > 1 and n_definition_ids < n_events:
        raise SystemExit(
            f"--id-buckets={args.id_buckets} needs lossless definition ids, but only "
            f"{n_definition_ids}/{n_events} samples carry them (legacy fp16 corpus). "
            "Re-collect with --format compact (current collector writes integer ids) "
            "or use --compact-dtype float32; see reports/explore/literature_review.md §1."
        )
    if n_events and n_definition_ids < n_events:
        print(
            f"[warn] {n_events - n_definition_ids}/{n_events} samples lack exact definition "
            "ids (legacy fp16 corpus); identity features are unreliable for this run",
            flush=True,
        )
    # History channel: the marker is computed from the decoded token tensors (a
    # cached store may predate the field). It is stamped into the checkpoint so
    # inference keeps old, history-free models history-free.
    has_history = store_history_flag(train_full)
    print(f"[history] store contains history tokens: {has_history}", flush=True)
    if has_history and not args.history_branch:
        print(
            "[WARN] history-bearing store with --history-branch OFF: the public mean-pool "
            "excludes the history token rows, so this arm ignores history entirely. Do not "
            "report it as a history arm. The historical all-token mean-pool is the known-broken "
            "dilution baseline: a warm-started teacher collapsed from val_acc 0.8710 to 0.3680 "
            "(val_ce 0.3149 -> 28.9867). Pass --history-branch to give history its own "
            "zero-initialised pooling.",
            flush=True,
        )
    print(f"[history] history branch: {bool(args.history_branch)}", flush=True)
    if args.init_from:
        from train.model import checkpoint_encoder_config

        saved_encoder = checkpoint_encoder_config(args.init_from) or {}
        expected_history = bool(saved_encoder.get("include_history", False))
        if expected_history != has_history:
            message = (
                f"--init-from {args.init_from} expects history="
                f"{expected_history} (encoder_config['include_history']), but the "
                f"store has history={has_history}. Training would feed a different "
                "input format than the checkpoint was trained on."
            )
            if not args.allow_history_mismatch:
                raise SystemExit(
                    message
                    + " Pass --allow-history-mismatch only if you really mean to "
                    "re-interpret the trunk."
                )
            print(f"[warn] {message} (allowed by --allow-history-mismatch)", flush=True)
    train_store, n_train = _subsample(train_full, args.train_limit, args.seed)
    val_store, n_val = _subsample(val_full, args.val_limit, args.seed + 1)
    print(
        f"[load] cache {args.store_cache} in {time.perf_counter() - t0:.0f}s; "
        f"train={n_train} (of {len(train_full)}) val={n_val} (of {len(val_full)})",
        flush=True,
    )
    # D30: privileged state is critic-only. Auto-detect from the *full* store so a
    # random subsample that happens to miss the tail cannot flip the architecture.
    n_privileged_full = train_full.n_privileged()
    if args.privileged is None:
        use_privileged = n_privileged_full > 0
        if use_privileged:
            print(
                f"[priv] auto-enabled: {n_privileged_full}/{len(train_full)} train samples "
                "carry privileged state (use --no-privileged to opt out)",
                flush=True,
            )
    else:
        use_privileged = bool(args.privileged)
        if use_privileged and n_privileged_full == 0:
            raise SystemExit(
                f"--privileged requested but the store has no privileged vectors "
                f"(0/{len(train_full)} train samples). Rebuild it from a replay corpus "
                "collected with privileged_state capture, or drop --privileged."
            )
        if not use_privileged and n_privileged_full:
            print(
                f"[priv] disabled explicitly: {n_privileged_full}/{len(train_full)} samples "
                "carry privileged state that will be ignored",
                flush=True,
            )
    if use_privileged and len(train_full):
        sample_widths = {
            int(vec.numel()) for vec in train_full.priv if isinstance(vec, torch.Tensor) and vec.numel()
        }
        expected_width = int(encoder.privileged_state_dim)
        if sample_widths and sample_widths != {expected_width}:
            # A structured/histogram mix would silently feed the critic the wrong
            # vector (or crash with a shape error much later). Fail at load time.
            raise SystemExit(
                f"store privileged width(s) {sorted(sample_widths)} != encoder "
                f"privileged_state_dim {expected_width} (encoder privileged_mode="
                f"{getattr(encoder.config, 'privileged_mode', 'histogram')!r}); "
                "collect the store with the matching --privileged-mode"
            )
    if args.arch == "transformer":
        cfg = transformer_config_for_encoder(
            encoder, d_model=args.d_model,
            n_layers=args.n_layers, n_heads=args.n_heads,
            value_activation=args.value_activation,
            id_buckets=args.id_buckets, id_emb_dim=args.id_emb_dim,
            privileged=use_privileged, privileged_dropout=args.privileged_dropout,
            history=args.history_branch,
        )
        model = TransformerCVPN(cfg)
    else:
        cfg = config_for_encoder(encoder, d_model=args.d_model,
                                 value_activation=args.value_activation,
                                 id_buckets=args.id_buckets, id_emb_dim=args.id_emb_dim,
                                 privileged=use_privileged,
                                 privileged_dropout=args.privileged_dropout,
                                 history=args.history_branch)
        model = CVPN(cfg)
    if args.id_zero_init and zero_init_identity_branch(model):
        print("[init] identity branch zero-initialised (no-op at step 0)", flush=True)
    if args.init_from:
        from train.model import PRIVILEGED_PARAM_PREFIXES, load_cvpn_model

        source = load_cvpn_model(args.init_from)
        try:
            # Non-strict only for newly added branches (A2 identity / D30
            # privileged critic); every other key or shape mismatch still raises.
            missing = load_state_dict_compatible(model, source.state_dict())
        except RuntimeError as exc:
            raise SystemExit(
                f"--init-from architecture mismatch ({args.init_from}): {exc}"
            ) from exc
        missing_ids = [k for k in missing if not k.startswith(PRIVILEGED_PARAM_PREFIXES)]
        missing_priv = [k for k in missing if k.startswith(PRIVILEGED_PARAM_PREFIXES)]
        note = f" ({len(missing_ids)} new identity tensors)" if missing_ids else ""
        if missing_priv:
            note += (
                f" ({len(missing_priv)} new privileged-critic tensors; priv_null=0, "
                "value preserved bitwise until privileged state is used)"
            )
        if missing_ids and not args.id_zero_init:
            # Missing id tensors are randomly initialised by load_state_dict;
            # make the new branch a no-op instead of silently perturbing a
            # pre-A2 trunk (A2 post-mortem, P0).
            zero_init_identity_branch(model)
            note += " zero-initialised (no-op)"
        print(f"[init] weights <- {args.init_from}{note}", flush=True)
    out = Path(args.out)
    ensure_dir(out.parent)
    best_out = Path(args.best_out) if args.best_out else out.with_name(
        f"{out.stem}.best{out.suffix or '.pt'}"
    )
    config = Config(
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        seed=args.seed, device=args.device, weight_decay=args.weight_decay,
        loss=args.loss,
        value_loss=args.value_loss, value_smooth=args.value_smooth,
        pg_entropy=args.pg_entropy,
        pg_anchor_kl=args.pg_anchor_kl,
        batch_games=args.batch_games,
        batch_samples_cap=args.batch_samples_cap,
        grad_clip=args.grad_clip,
        pg_gae_lambda=args.pg_gae_lambda,
        critic_only=args.critic_only,
        freeze_critic=args.freeze_critic,
        pg_advantage_norm=not args.no_pg_advantage_norm,
        privileged=bool(use_privileged and getattr(model, "has_privileged", False)),
        privileged_dropout=args.privileged_dropout,
        history_branch=bool(getattr(model.config, "history_branch", False)),
        save_best=args.save_best,
        select_metric=args.select_metric,
        best_path=str(best_out) if args.save_best else None,
    )
    history, train_seconds = train(
        train_store, val_store, model, config,
        encoder_config=encoder.to_dict(),
    )
    model.save(str(out), encoder_config=with_history_flag(encoder.to_dict(), has_history))
    report = {
        "kind": "datafirst_bc",
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "store_cache": args.store_cache,
        "arch": args.arch,
        "d_model": args.d_model,
        "has_history": has_history,
        "history_branch": bool(getattr(model.config, "history_branch", False)),
        "config": asdict(config),
        "store_meta": meta,
        "n_train_full": len(train_full),
        "n_val_full": len(val_full),
        "n_train": n_train,
        "n_val": n_val,
        "train_limit": args.train_limit,
        "train_seconds": train_seconds,
        "history": history,
        "checkpoint": str(out),
        "best_checkpoint": str(best_out) if args.save_best else None,
        "best_epoch": config.best_epoch,
        "best_metric": config.best_metric,
        "n_definition_ids": n_definition_ids,
        "n_events": n_events,
        "privileged": bool(getattr(config, "privileged", False)),
        "privileged_dim": int(getattr(model.config, "privileged_dim", 0) or 0),
        "n_privileged": train_full.n_privileged(),
        "n_missing_privileged": len(train_full) - train_full.n_privileged(),
        "engine_lock": load_engine_lock(),
        "runtime": runtime_metadata(),
    }
    if args.report:
        rp = Path(args.report)
        ensure_dir(rp.parent)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] ckpt={out} train_seconds={train_seconds}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
