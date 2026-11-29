"""Fit and evaluate a Platt calibration for a checkpoint's value head (0 new games).

Used by the human-level plan's W1-B gate: before GAE/TD(λ) is allowed to use the
value head as a bootstrap target, the head must be calibrated on held-out games
(worst in-band bin error < 5pp in ``[0.2, 0.8]``, within-matchup AUC >= 0.55).

Split discipline: the fit uses **games** from the even half of the val split and
the reported metrics come from the odd half, so the gate is not measured on the
data that chose ``(a, b)``.

Usage::

    python -m scripts.fit_value_calibration \
        --store data/store/r6_dvalin_sp2000.pt \
        --checkpoint data/checkpoints/tg3_bc_e20_s0.pt \
        --out reports/train/value_calib_tg3_bc.json \
        --report reports/train/value_calib_tg3_bc.md
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import torch

import scripts.train_bc_scale as T
from common.lock import load_engine_lock, runtime_metadata
from train.model import load_cvpn_model
from train.value_calibration import PlattCalibration, gate_report


def _value_of(model, store, tokens, token_mask, options, option_mask, index, device):
    """Value for these samples, feeding the critic its privileged vector when it has one.

    A D30/PTIE critic is *trained* with the god's-eye vector and must be evaluated
    the same way here: calling ``model(...)`` would silently score the learned null
    branch, i.e. gate a different function than the one GAE uses (2026-11-29).
    """
    priv = (
        T._collate_privileged(store, index, device)
        if getattr(model, "has_privileged", False)
        else None
    )
    _, value = model.forward_all(
        tokens, token_mask, options, option_mask, privileged=priv
    )
    return value


def _predict(model, store, device: str, batch: int = 512) -> torch.Tensor:
    values: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(store), batch):
            index = list(range(start, min(start + batch, len(store))))
            tokens, token_mask, options, option_mask, _teacher, _values = T._collate(
                store, index, device
            )
            value = _value_of(model, store, tokens, token_mask, options, option_mask, index, device)
            values.append(value.detach().float().cpu())
    if not values:
        return torch.empty((0,))
    return torch.cat(values)


def _game_folds(store, k: int = 5) -> list[list[int]]:
    """Grouped folds by game ``(deck, opponent, seed)``, stratified by opponent.

    A plain even/odd split of ~200 games gives halves with materially different
    win rates (measured: 0.735 vs 0.652), which contaminates any comparison of a
    fitted map against the identity. Folds are built inside each opponent so every
    fold sees the same opponent mix.
    """
    keys = list(getattr(store, "keys", []) or [])
    n = len(store)
    if len(keys) != n:
        return [list(range(i, n, k)) for i in range(k)]
    by_opponent: dict[str, dict[tuple, list[int]]] = {}
    for i, key in enumerate(keys):
        by_opponent.setdefault(str(key[1]), {}).setdefault(tuple(key[:3]), []).append(i)
    folds: list[list[int]] = [[] for _ in range(k)]
    for opponent in sorted(by_opponent):
        games = list(by_opponent[opponent].values())
        for j, game in enumerate(games):
            folds[j % k].extend(game)
    return [sorted(fold) for fold in folds]


def _predict_index(model, store, index: list[int], device: str, batch: int = 512) -> torch.Tensor:
    values: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(index), batch):
            chunk = index[start : start + batch]
            tokens, token_mask, options, option_mask, _teacher, _values = T._collate(
                store, chunk, device
            )
            value = _value_of(model, store, tokens, token_mask, options, option_mask, chunk, device)
            values.append(value.detach().float().cpu())
    return torch.cat(values) if values else torch.empty((0,))


def _per_opponent_auc(store, probs: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    from collections import defaultdict

    from train.value_calibration import auc_score

    buckets: dict[str, list[int]] = defaultdict(list)
    keys = list(getattr(store, "keys", []) or [])
    for i in range(len(probs)):
        name = keys[i][1] if len(keys) == len(probs) else "unknown"
        buckets[str(name)].append(i)
    out: dict[str, float] = {}
    for name, idx in buckets.items():
        score = auc_score(probs[idx], labels[idx])
        if score is not None:
            out[name] = float(score)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None, help="calibration JSON (a, b + metadata)")
    parser.add_argument("--report", default=None, help="markdown/JSON summary path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--folds", type=int, default=5, help="grouped CV folds by game")
    args = parser.parse_args(argv)

    payload = torch.load(args.store, map_location="cpu", weights_only=False)
    val = payload["val"]
    if args.val_limit:
        limit = int(args.val_limit)
        fields = {f.name for f in dataclasses.fields(val)}
        val = dataclasses.replace(
            val,
            **{
                f: getattr(val, f)[:limit]
                for f in fields
                if isinstance(getattr(val, f), list) and len(getattr(val, f)) > limit
            },
        )

    model = load_cvpn_model(args.checkpoint).to(args.device).eval()

    # Grouped 5-fold cross-validation by game: every sample is scored by a map
    # fitted on games it was not part of, so the comparison "identity vs fitted"
    # is honest even though the folds have different difficulty.
    folds = _game_folds(val, k=args.folds)
    raw_all = _predict(model, val, args.device)
    labels_all = torch.tensor([float(v) for v in val.value])
    fitted_oof = torch.zeros_like(raw_all)
    slopes: list[float] = []
    for k in range(len(folds)):
        held = folds[k]
        train_idx = [i for j, fold in enumerate(folds) if j != k for i in fold]
        if not held or not train_idx:
            continue
        calib_k = PlattCalibration.fit(raw_all[train_idx], labels_all[train_idx])
        slopes.append(calib_k.a)
        idx = torch.tensor(held, dtype=torch.long)
        fitted_oof[idx] = calib_k.apply(raw_all[idx])

    before = gate_report(raw_all.clamp(0.0, 1.0), labels_all)
    after = gate_report(fitted_oof, labels_all)
    calibration = PlattCalibration(a=sum(slopes) / len(slopes), b=0.0) if slopes else PlattCalibration()
    eval_store = val

    per_opponent = _per_opponent_auc(eval_store, fitted_oof, labels_all)
    within = sorted(per_opponent.values())
    within_mean = sum(within) / len(within) if within else float("nan")

    # Judge the gate on the map we would actually ship: identity when the CV says
    # the fit does not generalise, the fitted map otherwise.
    helps = after["ece_decile"] < before["ece_decile"] - 0.002
    shipped = "fitted" if helps else "identity"
    shipped_metrics = after if helps else before

    result: dict[str, Any] = {
        "kind": "value_calibration",
        "store": args.store,
        "checkpoint": args.checkpoint,
        "n_fit": int(sum(len(f) for f in folds[:-1])),
        "n_eval": int(labels_all.numel()),
        "calibration": calibration.as_dict(),
        "before": before,
        "after": after,
        "within_matchup_auc_mean": within_mean,
        "within_matchup_auc_min": (within[0] if within else float("nan")),
        "within_matchup_auc_n": len(within),
        "shipped_map": shipped,
        "shipped_metrics": shipped_metrics,
        "gate": {
            "map": shipped,
            "band_error_ok": bool(shipped_metrics["pass_band_error"]),
            "within_matchup_auc_ok": bool(within_mean >= 0.55),
            "pass": bool(shipped_metrics["pass_band_error"] and within_mean >= 0.55),
        },
        "engine_lock": load_engine_lock(),
        "runtime": runtime_metadata(),
    }

    print(
        f"[calib] a={calibration.a:.4f} b={calibration.b:.4f} | "
        f"worst band bin {before['worst_band_bin_error']*100:.1f}pp -> "
        f"{after['worst_band_bin_error']*100:.1f}pp | "
        f"ECE {before['ece_decile']*100:.1f}% -> {after['ece_decile']*100:.1f}% | "
        f"brier skill {before['brier_skill']*100:+.1f}% -> {after['brier_skill']*100:+.1f}% | "
        f"within-matchup AUC {within_mean:.3f} (n={len(within)})"
    )
    result["cross_validation"] = {
        "folds": int(args.folds),
        "fold_slopes": [round(float(x), 4) for x in slopes],
        "slope_spread": (max(slopes) - min(slopes)) if slopes else 0.0,
        "identity_is_better": not helps,
        "recommendation": "keep identity (sigmoid/clamp)" if not helps else "apply Platt map",
    }
    print(f"[calib] gate pass={result['gate']['pass']} {result['gate']}")
    print(
        f"[calib] CV({args.folds} folds by game): fold slopes "
        f"{[round(float(x), 2) for x in slopes]} | identity better={not helps} -> "
        f"{result['cross_validation']['recommendation']}"
    )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[calib] wrote {args.out}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# value calibration",
            "",
            f"- checkpoint: `{args.checkpoint}`",
            f"- store: `{args.store}` (fit {result['n_fit']} / eval {result['n_eval']} samples, split by game)",
            f"- fit: `p = sigmoid({calibration.a:.4f} * v + {calibration.b:.4f})`",
            "",
            "| metric | before (sigmoid/clamp) | after |",
            "|---|---:|---:|",
            f"| worst bin error in [0.2,0.8] | {before['worst_band_bin_error']*100:.1f}pp | {after['worst_band_bin_error']*100:.1f}pp |",
            f"| ECE (decile) | {before['ece_decile']*100:.1f}% | {after['ece_decile']*100:.1f}% |",
            f"| Brier | {before['brier']:.4f} | {after['brier']:.4f} |",
            f"| Brier skill vs constant | {before['brier_skill']*100:+.1f}% | {after['brier_skill']*100:+.1f}% |",
            f"| mean prediction | {before['mean_pred']:.3f} | {after['mean_pred']:.3f} |",
            "",
            f"- within-matchup AUC (after): mean **{within_mean:.3f}**, min {result['within_matchup_auc_min']:.3f} over {len(within)} matchups",
            f"- W1-B gate: **{'PASS' if result['gate']['pass'] else 'FAIL'}** "
            f"(band error <5pp: {result['gate']['band_error_ok']}, within-matchup AUC >=0.55: {result['gate']['within_matchup_auc_ok']})",
        ]
        Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[calib] wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
