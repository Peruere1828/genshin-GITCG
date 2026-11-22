"""Parity check: does notify coalescing change the game? (overlay gate)

Coalescing is only allowed if it is **observationally transparent**: same winner,
same round count, same decision stream (chosen codes, in order), same legal option
sets *and order* (our labels are positional — C3/C6), same final state.

Why it can be transparent: the coalesced mode defers state export and delivers it
once, immediately before each RPC, so the state a policy sees at a decision point
is the same state the per-mutation contract would have left it with. What it drops
is the intermediate mutation stream, which only PvE event recording consumes.

Usage::

    python -m scripts.check_notify_parity --games 20
    python -m scripts.check_notify_parity --games 20 --contestant neural:data/checkpoints/tg3_bc_e20_s0.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from envs.decks import deck_spec
from envs.match import run_match
from envs.policy import build_policy, expert_policy


def _run(
    deck0,
    deck1,
    seed: int,
    *,
    contestant: str | None,
    notify_mode: str,
):
    if contestant:
        pol0 = build_policy(contestant, seed=seed, role="contestant")
    else:
        pol0 = expert_policy(deck0.name, seed=seed)
    pol1 = expert_policy(deck1.name, seed=seed)
    return run_match(
        deck0,
        deck1,
        pol0,
        pol1,
        seed=seed,
        record_decisions=True,
        record_final_state=True,
        notify_mode=notify_mode,
    )


def _fingerprint(record) -> dict[str, Any]:
    decisions = sorted(record.decisions, key=lambda d: (d.player, d.step_index))
    return {
        "winner": record.winner,
        "rounds": record.rounds,
        "error": record.error,
        "truncated": record.truncated,
        "codes": [int(d.chosen_action_code) for d in decisions],
        "steps": [(int(d.player), int(d.step_index), str(d.request_type)) for d in decisions],
        "legal": [tuple(int(c) for c in d.legal_action_codes) for d in decisions],
        "fallbacks": (int(record.fallbacks0), int(record.fallbacks1)),
        "final_state": record.final_state_json,
    }


def compare(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    for key in ("winner", "rounds", "error", "truncated", "fallbacks", "final_state"):
        if a[key] != b[key]:
            issues.append(f"{key}: full={a[key]!r} coalesce={b[key]!r}")
    if a["codes"] != b["codes"]:
        first = next(
            (i for i, (x, y) in enumerate(zip(a["codes"], b["codes"])) if x != y), None
        )
        issues.append(
            f"chosen code stream differs at index {first} "
            f"({len(a['codes'])} vs {len(b['codes'])} decisions)"
        )
    if a["legal"] != b["legal"]:
        first = next(
            (i for i, (x, y) in enumerate(zip(a["legal"], b["legal"])) if x != y), None
        )
        issues.append(
            f"legal option list differs at index {first}: "
            f"full={a['legal'][first] if first is not None else None} "
            f"coalesce={b['legal'][first] if first is not None else None} "
            "(order matters: labels are positional)"
        )
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--deck0", default="superconduct_aggro")
    parser.add_argument("--deck1", default="natlan_battleship")
    parser.add_argument("--contestant", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    deck0 = deck_spec(args.deck0)
    deck1 = deck_spec(args.deck1)
    failures = 0
    rows: list[dict[str, Any]] = []
    for i in range(args.games):
        seed = args.seed_start + i
        full = _run(deck0, deck1, seed, contestant=args.contestant, notify_mode="full")
        coal = _run(deck0, deck1, seed, contestant=args.contestant, notify_mode="coalesce")
        issues = compare(_fingerprint(full), _fingerprint(coal))
        if issues:
            failures += 1
            print(f"[parity] seed {seed}: FAIL")
            for issue in issues:
                print(f"[parity]   {issue}")
        rows.append({"seed": seed, "ok": not issues, "issues": issues})
        if not issues and (i + 1) % 5 == 0:
            print(f"[parity] {i + 1}/{args.games} games identical")

    summary = {
        "kind": "notify_parity",
        "games": args.games,
        "identical": args.games - failures,
        "failed": failures,
        "contestant": args.contestant,
        "rows": rows,
    }
    print(
        f"[parity] {summary['identical']}/{summary['games']} identical "
        f"(winner/rounds/decision stream/legal order/final state)"
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
