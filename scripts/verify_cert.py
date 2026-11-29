"""Re-decide existing certification reports under the conservative paired gate.

Why: until 2026-11-29 the non-inferiority / merge gate read the **naive** per-pair
CI (`paired["ci_low"]`), which treats every game as independent even though games
against the same opponent share a matchup. `paired_difference` already computed a
t- and a bootstrap interval over opponents, but neither reached the decision. The
naive bound is also the most optimistic one, so historical PASS verdicts must be
re-checked (P0 of `reports/explore/next_plan_20261121.md` + oracle audit).

This script is read-only: it never reruns games. It prints, per report, the three
paired CI lower bounds, which one decides, the verdict under each, and the
probability that the observed effect would clear D32 (two disjoint sets).

Usage::

    python -m scripts.verify_cert reports/explore/cert_r7_gb50_s10300.json
    python -m scripts.verify_cert --glob 'reports/explore/cert_[!t]*.json'
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from eval.scoreboard import (
    PAIRED_CI_KEYS,
    noninferiority_gate,
    paired_power,
    pairs_for_power,
)

TOLERANCE = 0.02


def summarise(path: Path, tolerance: float = TOLERANCE) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    paired = payload.get("paired_vs_baseline")
    row: dict = {"report": str(path), "tag": payload.get("tag") or path.stem}
    if not paired:
        row["status"] = "no_paired_baseline"
        return row
    row.update(
        {
            "n_pairs": paired["n_pairs"],
            "delta": paired["delta"],
            "se": paired["se"],
            "ci_low_naive": paired.get("ci_low"),
            "ci_low_opponent_t": paired.get("opponent_cluster_ci_low"),
            "ci_low_cluster_boot": paired.get("cluster_boot_ci_low"),
        }
    )
    verdicts = {}
    for name in (*PAIRED_CI_KEYS, "conservative"):
        gate = noninferiority_gate(paired, tolerance=tolerance, ci=name)
        verdicts[name] = bool(gate["accept"])
    row["verdicts"] = verdicts
    row["flips"] = verdicts["naive"] and not verdicts["conservative"]
    row["power_single"] = paired_power(paired["delta"], paired["se"], rule="single")
    row["power_both_halves"] = paired_power(
        paired["delta"], paired["se"], rule="both_halves"
    )
    row["pairs_for_80pct_both"] = pairs_for_power(
        paired["delta"], se_at=paired["se"], n_at=paired["n_pairs"], rule="both_halves"
    )
    row["status"] = "ok"
    return row


def _fmt(value, spec: str = "+.3f") -> str:
    return "n/a" if value is None else format(value, spec)


def _print(rows: list[dict]) -> None:
    header = (
        f"{'tag':38s} {'n':>5s} {'delta':>7s} {'se':>5s} "
        f"{'naive':>7s} {'opp-t':>7s} {'boot':>7s} {'power1':>6s} {'power2':>6s} {'flip':>5s}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        if row["status"] != "ok":
            print(f"{row['tag'][:38]:38s} {row['status']}")
            continue
        print(
            f"{row['tag'][:38]:38s} {row['n_pairs']:5d} {row['delta']:+7.3f} "
            f"{row['se']:5.3f} {_fmt(row['ci_low_naive']):>7s} "
            f"{_fmt(row['ci_low_opponent_t']):>7s} {_fmt(row['ci_low_cluster_boot']):>7s} "
            f"{row['power_single']:6.2f} {row['power_both_halves']:6.2f} "
            f"{'YES' if row['flips'] else '-':>5s}"
        )
    print(
        "\npower1 = P(this Δ clears CI_low>0 on one seed set); power2 = D32 (both sets)."
        "\nflip = naive gate accepted, conservative (min over intervals) rejects."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", help="certification report JSON paths")
    parser.add_argument("--glob", default=None, help="glob of reports to audit")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    paths: list[Path] = [Path(p) for p in args.reports]
    if args.glob:
        paths.extend(Path(p) for p in sorted(glob.glob(args.glob)))
    if not paths:
        parser.error("give at least one report path or --glob")
    rows = [summarise(path, tolerance=args.tolerance) for path in paths]
    _print(rows)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"tolerance": args.tolerance, "rows": rows}, indent=2) + "\n",
                       encoding="utf-8")
        print(f"\nwrote {out}")
    flips = [row["tag"] for row in rows if row.get("flips")]
    print(f"\n{len(flips)} report(s) flip to FAIL under the conservative gate: {flips or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
