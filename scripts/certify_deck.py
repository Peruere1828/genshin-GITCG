"""D32 certification verdict from two already-run certification reports.

`PLAN.md` D32 says a deck is a **stable PASS** only when two disjoint 1,600-pair
seed sets both show `CI_low(Δ) > 0` *and* both point estimates are positive;
one half is **provisional**. That rule lived only in prose, so verdicts were read
off whichever interval the report printed — the naive per-pair one, which is the
most optimistic of the three `paired_difference` returns.

This script replays the decision from the stored reports (no games are played) and
prints the verdict under every estimator plus the design's power.

Usage::

    python -m scripts.certify_deck --deck dvalin_bonk \
        --a reports/explore/cert_r7_gb50_s10300.json \
        --b reports/explore/cert_r7_gb50_s10600.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.scoreboard import PAIRED_CI_KEYS, d32_verdict, pairs_for_power

CIS = (*PAIRED_CI_KEYS, "conservative")


def _paired(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    paired = payload.get("paired_vs_baseline")
    if not paired:
        raise SystemExit(f"{path} has no paired_vs_baseline block")
    return paired


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", required=True)
    parser.add_argument("--a", required=True, help="first certification report (seed set 1)")
    parser.add_argument("--b", required=True, help="second, disjoint seed set")
    parser.add_argument("--margin", type=float, default=0.0,
                        help="require CI_low > margin (D32 uses 0)")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    halves = [_paired(Path(args.a)), _paired(Path(args.b))]
    verdicts = {ci: d32_verdict(halves, ci=ci, margin=args.margin) for ci in CIS}

    print(f"deck {args.deck}  sets: {Path(args.a).name} / {Path(args.b).name}")
    header = f"{'estimator':12s} {'half1 CI_low':>13s} {'half2 CI_low':>13s} {'status':>13s} {'power':>6s}"
    print(header)
    print("-" * len(header))
    for ci, verdict in verdicts.items():
        low1, low2 = (row["ci_low"] for row in verdict["halves"])
        print(f"{ci:12s} {low1:+13.3f} {low2:+13.3f} {verdict['status']:>13s} {verdict['power']:6.2f}")

    for row in verdicts["conservative"]["halves"]:
        print(f"  half{row['half']}: n={row['n_pairs']} delta={row['delta']:+.3f} "
              f"se={row['se']:.3f} ci_used={row['ci_used']}")
    required = pairs_for_power(
        sum(row["delta"] for row in halves) / len(halves),
        se_at=verdicts["conservative"]["halves"][0]["se"],
        n_at=verdicts["conservative"]["halves"][0]["n_pairs"],
        rule="both_halves",
    )
    print(f"  pairs/half for 80% power on this effect: {required}")
    print(f"  -> verdict (conservative): {verdicts['conservative']['status']}")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"deck": args.deck, "verdicts": verdicts}, indent=2) + "\n",
                       encoding="utf-8")
        print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
