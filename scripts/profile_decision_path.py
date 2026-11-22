"""Where does a game's wall clock actually go? (0 new games, 1 core)

The engine-rewrite question ("port the simulator to C++") only makes sense if
the rule engine dominates a game's cost. Our L0 baseline (819 games/h/core) is
26x slower than the third-party C++ port's claimed 6 games/s, which is far more
than a language difference — so the split matters more than the headline number.

The decomposition is Amdahl-correct without touching the engine: the engine
drives us through callbacks (`PolicyPlayer._decide`), so

    wall = gap(engine rule computation + notification protobuf -> Python)
         + build(DecisionContext: owner tables, dice payment, legality)
         + policy(scripted rule eval / neural forward)

Buckets are measured by monkeypatching two methods, so nothing in `envs/` or the
engine changes and the game itself is identical.

Usage::

    python -m scripts.profile_decision_path --games 20 --workers 1
    python -m scripts.profile_decision_path --games 20 --contestant neural:data/checkpoints/tg3_bc_e20_s0.pt
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from typing import Any

import envs.match as M
from envs.decks import deck_spec
from envs.match import run_match
from envs.policy import build_policy, expert_policy


class Split:
    """Accumulated seconds per bucket, plus a per-decision histogram."""

    def __init__(self) -> None:
        self.total: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)

    def add(self, bucket: str, seconds: float) -> None:
        self.total[bucket] += seconds
        self.calls[bucket] += 1

    def share(self, bucket: str, wall: float) -> float:
        return self.total.get(bucket, 0.0) / wall if wall > 0 else float("nan")


def instrument(split: Split) -> None:
    """Time `_build` (context construction), `_decide` (callback) and `on_notify`."""
    original_build = M.PolicyPlayer._build
    original_decide = M.PolicyPlayer._decide
    original_notify = M.PolicyPlayer.on_notify

    def timed_build(self, request_type, request):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        try:
            return original_build(self, request_type, request)
        finally:
            split.add("build", time.perf_counter() - start)

    def timed_decide(self, request_type, request):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        build_before = split.total["build"]
        try:
            return original_decide(self, request_type, request)
        finally:
            elapsed = time.perf_counter() - start
            split.add("decide_total", elapsed)
            # Everything in the callback that is not context construction is the
            # policy itself (scripted rule evaluation, or a neural forward).
            split.total["policy"] += max(0.0, elapsed - (split.total["build"] - build_before))

    M.PolicyPlayer._build = timed_build  # type: ignore[method-assign]
    M.PolicyPlayer._decide = timed_decide  # type: ignore[method-assign]

    def timed_notify(self, notification):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        split.calls["notifications"] += 1
        try:
            return original_notify(self, notification)
        finally:
            split.total["notify_python"] += time.perf_counter() - start

    M.PolicyPlayer.on_notify = timed_notify  # type: ignore[method-assign]


def restore() -> None:
    import importlib

    importlib.reload(M)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--deck0", default="superconduct_aggro")
    parser.add_argument("--deck1", default="natlan_battleship")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument(
        "--contestant",
        default=None,
        help="policy spec for seat 0 (default: scripted expert for deck0)",
    )
    parser.add_argument(
        "--notify-mode",
        default="full",
        choices=["full", "coalesce"],
        help="overlay notify mode (coalesce = state exported once per decision)",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    deck0 = deck_spec(args.deck0)
    deck1 = deck_spec(args.deck1)
    split = Split()
    instrument(split)

    games: list[dict[str, Any]] = []
    try:
        for i in range(args.games):
            seed = args.seed_start + i
            if args.contestant:
                pol0 = build_policy(args.contestant, seed=seed, role="contestant")
            else:
                pol0 = expert_policy(args.deck0, seed=seed)
            pol1 = expert_policy(args.deck1, seed=seed)
            before = dict(split.total)
            start = time.perf_counter()
            record = run_match(
                deck0, deck1, pol0, pol1, seed=seed, notify_mode=args.notify_mode
            )
            wall = time.perf_counter() - start
            delta = {k: split.total[k] - before.get(k, 0.0) for k in split.total}
            games.append(
                {
                    "seed": seed,
                    "wall": wall,
                    "winner": record.winner,
                    "steps": getattr(record, "steps", None) or getattr(record, "turns", None),
                    **{f"s_{k}": v for k, v in delta.items()},
                }
            )
    finally:
        restore()

    wall = sum(g["wall"] for g in games)
    build = sum(g.get("s_build", 0.0) for g in games)
    decide = sum(g.get("s_decide_total", 0.0) for g in games)
    policy = sum(g.get("s_policy", 0.0) for g in games)
    notify_python = sum(g.get("s_notify_python", 0.0) for g in games)
    decisions = split.calls.get("decide_total", 0)
    notifications = split.calls.get("notifications", 0)
    engine = max(0.0, wall - decide - notify_python)

    payload = {
        "kind": "decision_path_profile",
        "games": len(games),
        "decisions": decisions,
        "notifications": notifications,
        "notifications_per_decision": round(notifications / decisions, 2) if decisions else None,
        "wall_seconds": round(wall, 3),
        "games_per_hour": round(len(games) / wall * 3600.0, 1) if wall else None,
        "decisions_per_second": round(decisions / wall, 2) if wall else None,
        "buckets": {
            "engine_and_binding": {
                "seconds": round(engine, 3),
                "share": round(engine / wall, 4) if wall else None,
                "ms_per_decision": round(engine / decisions * 1000, 3) if decisions else None,
            },
            "notify_python": {
                "seconds": round(notify_python, 3),
                "share": round(notify_python / wall, 4) if wall else None,
                "ms_per_notification": round(notify_python / notifications * 1000, 3)
                if notifications
                else None,
            },
            "build_context": {
                "seconds": round(build, 3),
                "share": round(build / wall, 4) if wall else None,
                "ms_per_decision": round(build / decisions * 1000, 3) if decisions else None,
            },
            "policy": {
                "seconds": round(policy, 3),
                "share": round(policy / wall, 4) if wall else None,
                "ms_per_decision": round(policy / decisions * 1000, 3) if decisions else None,
            },
        },
        "median_wall_per_game": round(statistics.median(g["wall"] for g in games), 3) if games else None,
        "policy_spec": args.contestant or f"expert:{args.deck0}",
        "notify_mode": args.notify_mode,
    }

    print(
        f"[profile] {len(games)} games, {decisions} decisions, {notifications} notifications "
        f"({payload['notifications_per_decision']} per decision), "
        f"{payload['games_per_hour']} games/h, {payload['decisions_per_second']} dec/s"
    )
    for name, row in payload["buckets"].items():
        unit = row.get("ms_per_notification", row.get("ms_per_decision"))
        label = "ms/notification" if "ms_per_notification" in row else "ms/decision"
        print(
            f"[profile]   {name:<20} {row['seconds']:7.2f}s  {row['share']*100:5.1f}%  "
            f"{unit:7.2f} {label}"
        )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"[profile] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
