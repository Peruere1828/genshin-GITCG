"""Memory-efficient large-scale behaviour-cloning from ``train.collect`` replay dirs.

The stock ``train.learning_curve`` / ``train.pipeline`` paths call
``train.data.load_samples`` which materialises every sample as an
``EncodedObservation`` (Python tuples of floats).  That is fine for the ~1e3-1e4
sample M3-CPU tier but blows past RAM at the 1e5-1e6 sample scale the "data-first"
reschedule targets.

This script streams the collector's per-game JSONL records, converts each
decision **straight to compact per-sample tensors** (tokens ``(T,65)``, options
``(K,68)``), drops the Python objects, and keeps only the tensors
in RAM.  Batches are padded to the *batch* max at train time (originals stay
variable length, so no global ``K=256`` padding blow-up).  Memory is therefore
~16 KB/sample instead of ~200 KB/sample, which is what makes a few 1e5-sample run
fit on a 30 GB box.

Selection is deterministic and order-independent: games are de-duplicated by the
full game identity ``(deck, opponent, seed)`` (A7 merges multi-deck corpora that
each restart ``--seed-start 0``, so the deck must be part of the key), split
train/val by a rule on ``(seed - seed_start)`` and sorted by ``(deck, opponent,
seed, step_index)`` before shuffling, so a rerun reproduces the same batches
regardless of the (completion-order) file layout.

``--max-train-samples`` / ``--max-val-samples`` are honoured deterministically
too (H2): the cap is applied after ordering the games by identity, never in file
order, so the same replay dir yields the same dataset twice. When a cap is set
the loader streams the dirs **twice** — a first pass enumerates each game's
identity and sample count, then a second pass loads only the accepted games up to
their per-game budget — which keeps both determinism and the bounded
(~16 KB/sample) memory footprint. Without a cap a single pass suffices, since the
post-load sort already makes the result order-independent.

Pure-policy BC: hard ``teacher_index`` CE + episode-outcome value regression.

Usage::

    python -m scripts.train_bc_scale --replays data/replays/datafirst_bc_sa \\
        --seed-start 1000000 --val-every 10 --max-train-samples 500000 \\
        --d-model 256 --epochs 30 --out data/checkpoints/big_d256.pt \\
        --report reports/train/big_d256_train.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from common.lock import load_engine_lock, runtime_metadata
from common.paths import ensure_dir
from envs.observation import default_encoder
from train.model import CVPN, TransformerCVPN, config_for_encoder, transformer_config_for_encoder


@dataclass
class Store:
    """Compact per-sample tensors (variable length, no padding)."""

    tokens: list[torch.Tensor]      # each (T_i, 65) float32
    options: list[torch.Tensor]     # each (K_i, 68) float32
    teacher: list[int]
    value: list[float]
    keys: list[tuple[str, str, int, int]]  # (deck, opponent, seed, step_index) for sorting
    # D30 privileged critic: per-sample god's-eye state, ``(P,)`` float32 or an
    # empty tensor when the corpus does not carry it. Never used by the actor.
    priv: list[torch.Tensor] = field(default_factory=list)
    # Producer-side history marker: True when the token rows include the
    # encoder's ``history`` token type. Stamped into the checkpoint's
    # ``encoder_config["include_history"]`` so inference never feeds history
    # tokens to a model trained without them.
    has_history: bool = False

    def __len__(self) -> int:
        return len(self.tokens)

    def __getattr__(self, name: str):
        # Stores cached by ``torch.save`` before D30 / the history marker have no
        # such entry in their instance dict. Return the historical default
        # instead of raising, so an old store still loads and simply reports
        # "privileged unavailable" / "no history channel".
        if name == "priv":
            return []
        if name == "has_history":
            return False
        raise AttributeError(name)

    def subset(self, indices: Sequence[int]) -> "Store":
        take = lambda xs: [xs[i] for i in indices]
        return Store(
            tokens=take(self.tokens),
            options=take(self.options),
            teacher=take(self.teacher),
            value=take(self.value),
            keys=take(self.keys),
            priv=take(self.priv) if self.priv else [],
            has_history=bool(self.has_history),
        )

    def n_privileged(self) -> int:
        """Samples carrying a non-empty privileged vector."""
        return sum(
            1 for vec in self.priv if isinstance(vec, torch.Tensor) and vec.numel() > 0
        )


def _is_val(seed: int, seed_start: int, val_every: int) -> bool:
    if val_every <= 0:
        return False
    return ((int(seed) - int(seed_start)) % int(val_every)) == 0


def _game_key(record: dict[str, Any]) -> tuple[str, str, int]:
    """Full game identity ``(deck, opponent, seed)``.

    ``deck`` is part of the key (A7): a multi-deck corpus collected with each deck
    restarting ``--seed-start 0`` has overlapping ``(opponent, seed)`` pairs, so
    dropping the deck would silently dedup distinct games away (H1).
    """
    return (str(record.get("deck", "")), str(record["opponent"]), int(record["seed"]))


def _iter_replay_records(replay_dirs: Sequence[str]) -> Iterator[dict[str, Any]]:
    """Yield parsed per-game records, skipping blanks and torn trailing lines."""
    for replay_dir in replay_dirs:
        samples_path = Path(replay_dir)
        if samples_path.is_dir():
            samples_path = samples_path / "samples.jsonl"
        if not samples_path.exists():
            raise SystemExit(f"no samples.jsonl under {replay_dir}")
        with samples_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn trailing line


def _decode_privileged(value: Any) -> torch.Tensor:
    """Decode ``observation["privileged_state"]`` from either payload format.

    Compact payloads store it as a base64 dense envelope (see
    ``train.data._encode_1d``), legacy payloads as a plain float list. Missing or
    empty stays an empty tensor, which means "privileged unavailable" downstream.
    """
    if value is None:
        return torch.empty(0, dtype=torch.float32)
    from train.data import _unpack_dense, is_dense_payload

    if is_dense_payload(value):
        arr = _unpack_dense(value).reshape(-1)
        if arr.size == 0:
            return torch.empty(0, dtype=torch.float32)
        return torch.as_tensor(arr, dtype=torch.float32).clone()
    if not value:
        return torch.empty(0, dtype=torch.float32)
    return torch.tensor(list(value), dtype=torch.float32)


def store_has_history(store: Store, limit: int = 2000) -> bool:
    """True when the store's token rows contain the encoder's ``history`` token.

    The token layout starts with the token-type one-hot, so a row is a history
    token when ``argmax(type_one_hot)`` equals the index of ``"history"`` (9).
    Scans a bounded prefix (``limit`` samples) to stay cheap on 1e5-sample
    stores: a hit is definitive ("any non-empty"), while an all-empty prefix is
    reported as False — exactly what a corpus collected with ``--no-history``
    (or by a pre-history collector) looks like.

    This is the *producer* side of the checkpoint marker: the trainer stamps
    ``encoder_config["include_history"]`` from it, and inference uses that marker
    to keep old, history-free checkpoints history-free.
    """
    from reps.observation_encoder import _TOKEN_TYPES

    index = _TOKEN_TYPES.index("history")
    n_types = len(_TOKEN_TYPES)
    for tokens in store.tokens[:limit]:
        if tokens.numel() == 0:
            continue
        types = tokens[:, :n_types].argmax(dim=-1)
        if bool((types == index).any()):
            return True
    return False


def store_history_flag(store: Store) -> bool:
    """Recorded ``has_history`` when a builder recorded ``True``, else scan.

    A recorded ``True`` is trusted (it is definitive). A recorded ``False`` —
    including the dataclass default on an in-memory store, or a field that an old
    cache never had — is re-checked against the tokens, so the marker can never
    silently claim "no history" for a store that actually has history tokens.
    """
    cached = getattr(store, "__dict__", {}).get("has_history")
    if cached:
        return True
    return store_has_history(store)


def with_history_flag(encoder_config: dict[str, Any] | None, has_history: bool) -> dict[str, Any]:
    """Return ``encoder_config`` with the producer-side ``include_history`` stamp.

    The stamp is authoritative for this checkpoint: it records what the model's
    inputs actually contained, so ``NeuralPolicy`` can refuse to attach a
    ``MatchHistory`` to a model that never saw the history channel.
    """
    config = dict(encoder_config) if encoder_config else {}
    config["include_history"] = bool(has_history)
    return config


def _plan_budgets(
    replay_dirs: Sequence[str],
    *,
    seed_start: int,
    val_every: int,
    max_train_samples: int | None,
    max_val_samples: int | None,
) -> tuple[dict[tuple[str, str, int], int], int, int]:
    """Pass 1: enumerate games and pick a deterministic per-game sample budget.

    Returns ``(budgets, skipped, duplicates)`` where ``budgets`` maps a game's
    full identity to the number of samples to load for it. Games are visited in
    sorted-identity order, so *which* games survive the cap never depends on the
    (completion-order) file layout. Only identities + counts are held (never the
    samples), so the pass stays memory-bounded even on a huge corpus.
    """
    manifest: dict[tuple[str, str, int], int] = {}
    seen: set[tuple[str, str, int]] = set()
    skipped = duplicates = 0
    for record in _iter_replay_records(replay_dirs):
        if record.get("error"):
            skipped += 1
            continue
        key = _game_key(record)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        manifest[key] = len(record.get("samples", ()))
    budgets: dict[tuple[str, str, int], int] = {}
    used_train = used_val = 0
    for key in sorted(manifest):
        is_val = _is_val(key[2], seed_start, val_every)
        cap = max_val_samples if is_val else max_train_samples
        count = manifest[key]
        if cap is None:
            take = count
        else:
            remaining = cap - (used_val if is_val else used_train)
            if remaining <= 0:
                continue
            take = min(count, remaining)
        budgets[key] = take
        if is_val:
            used_val += take
        else:
            used_train += take
    return budgets, skipped, duplicates


def load_store(
    replay_dirs: Sequence[str],
    *,
    seed_start: int,
    val_every: int,
    max_train_samples: int | None,
    max_val_samples: int | None,
    device: str = "cpu",
    progress_every: int = 500,
) -> tuple[Store, Store, dict[str, Any]]:
    """Stream replay dirs into compact (train, val) stores.

    Deterministic and order-independent (H2). When a sample cap is set the dirs
    are streamed twice: :func:`_plan_budgets` picks the accepted games (and each
    one's budget) in sorted-identity order, then the load pass reads only those
    games. Without a cap a single pass is enough because the final sort removes
    any dependence on file order.
    """
    train = Store(tokens=[], options=[], teacher=[], value=[], keys=[])
    val = Store(tokens=[], options=[], teacher=[], value=[], keys=[])
    caps_set = max_train_samples is not None or max_val_samples is not None
    n_skipped = n_dup = 0
    remaining: dict[tuple[str, str, int], int] | None = None
    if caps_set:
        remaining, n_skipped, n_dup = _plan_budgets(
            replay_dirs,
            seed_start=seed_start,
            val_every=val_every,
            max_train_samples=max_train_samples,
            max_val_samples=max_val_samples,
        )
    n_games = 0
    seen: set[tuple[str, str, int]] = set()
    t0 = time.perf_counter()
    for record in _iter_replay_records(replay_dirs):
        if record.get("error"):
            if not caps_set:
                n_skipped += 1
            continue
        game_key = _game_key(record)
        if remaining is not None:
            # Pass-1 already deduped and budgeted; anything absent is either a
            # repeat of an accepted game or a game the cap rejected.
            if game_key not in remaining:
                continue
            budget: int | None = remaining.pop(game_key)
        else:
            if game_key in seen:
                n_dup += 1
                continue
            seen.add(game_key)
            budget = None
        deck, opponent, seed = game_key
        is_val = _is_val(seed, seed_start, val_every)
        dest = val if is_val else train
        payloads = record.get("samples", ())
        if budget is not None:
            payloads = payloads[:budget]
        for payload in payloads:
            obs = payload["observation"]
            dest.tokens.append(
                torch.tensor(obs["token_features"], dtype=torch.float32, device=device)
            )
            dest.options.append(
                torch.tensor(obs["option_features"], dtype=torch.float32, device=device)
            )
            dest.teacher.append(int(payload["teacher_index"]))
            dest.value.append(float(payload["value_target"]))
            dest.priv.append(_decode_privileged(obs.get("privileged_state")).to(device))
            dest.keys.append((deck, opponent, seed, int(payload.get("step_index", 0))))
        n_games += 1
        if progress_every and n_games % progress_every == 0:
            print(
                f"[store] games={n_games} train={len(train)} val={len(val)} "
                f"({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )
    # deterministic ordering independent of completion order
    for store in (train, val):
        order = sorted(range(len(store)), key=lambda i: store.keys[i])
        _reorder(store, order)
        store.has_history = store_has_history(store)
    meta = {
        "replay_dirs": list(replay_dirs),
        "games": n_games,
        "skipped_games": n_skipped,
        "duplicate_games": n_dup,
        "train_samples": len(train),
        "val_samples": len(val),
        "has_history": bool(train.has_history or getattr(val, "has_history", False)),
        "load_seconds": round(time.perf_counter() - t0, 1),
        "seed_start": seed_start,
        "val_every": val_every,
    }
    return train, val, meta


def _reorder(store: Store, order: Sequence[int]) -> None:
    for field_name in (
        "tokens", "options", "teacher", "value",
        "keys", "priv",
    ):
        seq = getattr(store, field_name)
        if len(seq) != len(order):
            # A legacy store (or one without privileged vectors) has no entries
            # for a newer field; leave it empty rather than failing the reorder.
            continue
        setattr(store, field_name, [seq[i] for i in order])


def _collate(store: Store, index: Sequence[int], device: str):
    """Pad a batch to its own max and stack (vectorised via ``pad_sequence``)."""
    from torch.nn.utils.rnn import pad_sequence

    toks = [store.tokens[i] for i in index]
    opts = [store.options[i] for i in index]
    b = len(index)
    t_lens = torch.tensor([t.shape[0] for t in toks])
    k_lens = torch.tensor([o.shape[0] for o in opts])
    tokens = pad_sequence(toks, batch_first=True).to(device)
    options = pad_sequence(opts, batch_first=True).to(device)
    token_mask = (
        torch.arange(tokens.shape[1]).unsqueeze(0) < t_lens.unsqueeze(1)
    ).to(device)
    option_mask = (
        torch.arange(options.shape[1]).unsqueeze(0) < k_lens.unsqueeze(1)
    ).to(device)
    teacher = torch.tensor([store.teacher[i] for i in index], dtype=torch.long, device=device)
    values = torch.tensor([store.value[i] for i in index], dtype=torch.float32, device=device)
    return tokens, token_mask, options, option_mask, teacher, values


def _collate_privileged(store: Store, index: Sequence[int], device: str):
    """Stack the batch's god's-eye vectors into ``(B, P)`` float32, or ``None``.

    Kept separate from :func:`_collate` so its 6-tuple arity (and therefore every
    existing caller, e.g. ``scripts/compare_offline_rl.py``) is unchanged. Returns
    ``None`` when the store carries no privileged state at all; samples that are
    individually missing get a zero row (they are counted as "missing" in the
    train report) so a partially captured corpus can still be trained.
    """
    priv = getattr(store, "priv", None) or []
    if not priv:
        return None
    vectors = [priv[i] for i in index]
    dims = {int(v.numel()) for v in vectors}
    if dims == {0}:
        return None
    nonempty = {d for d in dims if d > 0}
    if len(nonempty) != 1:
        raise ValueError(f"ragged privileged widths in batch: {sorted(dims)}")
    dim = nonempty.pop()
    out = torch.zeros(len(index), dim, dtype=torch.float32)
    for row, vec in enumerate(vectors):
        if int(vec.numel()):
            out[row] = vec.to(dtype=torch.float32).reshape(-1)
    return out.to(device)


def _value_loss(value: torch.Tensor, targets: torch.Tensor, config, model) -> torch.Tensor:
    """Episode-outcome loss for the value head (H3).

    Contract: ``mse`` regresses whatever the head outputs (the historical path:
    identity activation); ``brier``/``bce`` are proper scoring rules that require a
    probability head (``value_activation="sigmoid"``), and are refused otherwise so a
    raw-logit head can never be silently trained as if it were a probability.
    """
    kind = getattr(config, "value_loss", "mse") if config is not None else "mse"
    smooth = float(getattr(config, "value_smooth", 0.0) or 0.0) if config is not None else 0.0
    target = targets * (1.0 - 2.0 * smooth) + smooth if smooth else targets
    activation = getattr(getattr(model, "config", None), "value_activation", "identity")
    if kind == "mse":
        return F.mse_loss(value, target)
    if activation != "sigmoid":
        raise ValueError(f"value_loss={kind!r} needs value_activation='sigmoid'")
    if kind == "brier":
        return F.mse_loss(value, target)
    if kind == "bce":
        p = value.clamp(1e-4, 1 - 1e-4)
        return -(target * p.log() + (1 - target) * (1 - p).log()).mean()
    raise ValueError(f"unknown value_loss: {kind!r}")


def game_groups(store: Store) -> list[list[int]]:
    """Contiguous sample-index groups, one per game ``(deck, opponent, seed)``.

    The store is sorted by ``keys = (deck, opponent, seed, step_index)``, so a game
    is a contiguous run of samples. Grouping is what makes a *game-level* batch
    possible: the episode return is constant inside a game, so a batch spanning
    many games is the smallest unit on which the PG advantage has real spread.
    """
    keys = getattr(store, "keys", None) or []
    n = len(store)
    if n == 0:
        return []
    if len(keys) != n:
        return [list(range(n))]
    # Group by the key *value*, not by adjacency: the builder sorts by
    # (deck, opponent, seed, step_index), but a ``--train-limit`` subset keeps the
    # shuffle order and is no longer contiguous. A dict keeps one list per game
    # while preserving first-seen order, so both layouts work.
    by_game: dict[tuple, list[int]] = {}
    for i, key in enumerate(keys):
        by_game.setdefault(tuple(key[:3]), []).append(i)
    return list(by_game.values())


def game_batches(
    store: Store,
    batch_games: int,
    *,
    max_samples: int = 8192,
    rng=None,
) -> Iterator[list[int]]:
    """Yield sample-index batches of **whole games**, ``>= batch_games`` per batch.

    Why: with the historical ``--batch-size 256`` (~5 games of ~45 decisions) the
    PG advantage is dominated by *which* games happened to land in the batch
    (measured 2026-11-20: the same round moved +0.015 / -0.128 between seeds).
    Grouping by game makes the per-batch advantage average over >= batch_games
    independent outcomes, which is the variance the 1-epoch round was drowning in.

    ``max_samples`` bounds the memory of one batch (tokens are variable length);
    a game is never split across batches. The order of games is shuffled by
    ``rng`` (one ``random.Random`` per epoch), so runs stay reproducible.
    """
    games = game_groups(store)
    if not games:
        return
    if rng is not None:
        rng.shuffle(games)
    batch: list[int] = []
    size = 0
    for game in games:
        if batch and (len(batch) >= batch_games or size + len(game) > max_samples):
            yield batch
            batch, size = [], 0
        batch.extend(game)
        size += len(game)
    if batch:
        yield batch


def game_blocks(store: Store, index: Sequence[int]) -> list[tuple[int, int]]:
    """Positions in ``index`` that belong to one game, as ``[start, end)``.

    ``game_batches`` appends whole games in order, so a batch is a concatenation of
    contiguous game runs. The blocks give the reverse recursion in
    :func:`gae_advantages` its segment boundaries (a game end is where the episode
    return replaces the bootstrap).
    """
    keys = getattr(store, "keys", None)
    if not keys or len(keys) != len(store):
        raise ValueError("GAE needs per-sample game keys (Store.keys)")
    blocks: list[tuple[int, int]] = []
    start = 0
    previous = None
    for position, sample in enumerate(index):
        key = tuple(keys[sample][:3])
        if previous is not None and key != previous:
            blocks.append((start, position))
            start = position
        previous = key
    blocks.append((start, len(index)))
    return blocks


def gae_advantages(
    store: Store,
    index: Sequence[int],
    values: torch.Tensor,
    returns: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """GAE(λ) over each game's decision sequence, with the episode return as terminal reward.

    In this game the reward is 0 until the game ends and then equals the episode
    score, so for a segment of values ``V_1..V_T`` and return ``G``::

        δ_t = V_{t+1} − V_t      (t < T)        δ_T = G − V_T
        A_t = Σ_{k≥t} λ^{k−t} δ_k                (λ = 1 ⇒ A_t = G − V_t)

    ``λ = 1`` is the historical Monte-Carlo advantage, so the new mechanism is a
    strict interpolation, not a different objective. ``values``/``returns`` are
    ``(B,)`` in the order of ``index``; ``values`` is detached inside.

    Vectorised per segment via ``A_t = λ^{−t} · Σ_{k≥t} λ^k δ_k`` (the training γ is
    1, so the exponent stays in a safe range: λ^{−43} ≈ 9 at λ = 0.95).
    """
    if values.dim() != 1 or values.shape[0] != len(index):
        raise ValueError("values must be (len(index),)")
    v = values.detach()
    out = torch.zeros_like(v)
    for start, end in game_blocks(store, index):
        seg_v = v[start:end]
        seg_r = returns[start:end].detach()
        length = end - start
        delta = torch.empty_like(seg_v)
        if length > 1:
            delta[:-1] = seg_v[1:] - seg_v[:-1]
        delta[-1] = seg_r[-1] - seg_v[-1]
        if lam <= 0.0:
            out[start:end] = delta
            continue
        weights = torch.pow(
            torch.as_tensor(float(lam), dtype=seg_v.dtype, device=seg_v.device),
            torch.arange(length, dtype=seg_v.dtype, device=seg_v.device),
        )
        tail = torch.flip(torch.cumsum(torch.flip(delta * weights, [0]), 0), [0])
        out[start:end] = tail / weights
    return out


def run_batch(model, store, index, device, value_coef,
              config=None, privileged=None, anchor=None):
    tokens, token_mask, options, option_mask, teacher, values = _collate(store, index, device)
    if privileged is None and config is not None and getattr(config, "privileged", False):
        # D30: privileged state feeds the critic only; the policy loss below is
        # still computed from the public-observation logits alone.
        privileged = _collate_privileged(store, index, device)
    critic_only = bool(getattr(config, "critic_only", False)) if config is not None else False
    if privileged is not None:
        logits, value = model.forward_all(
            tokens, token_mask, options, option_mask, privileged=privileged,
            detach_value_input=critic_only,
        )
    elif critic_only:
        logits, value = model.forward_all(
            tokens, token_mask, options, option_mask, detach_value_input=True
        )
    else:
        logits, value = model(tokens, token_mask, options, option_mask)
    loss_kind = getattr(config, "loss", "ce") if config is not None else "ce"
    extra: dict[str, float] = {}
    raw = F.cross_entropy(logits, teacher, reduction="none")
    if loss_kind == "ce":
        policy_loss = raw.mean()
    elif loss_kind == "pg":
        # Online RL: ``teacher`` is the action the *sampling* policy took.
        logp = F.log_softmax(logits, dim=-1)
        chosen = logp.gather(1, teacher.unsqueeze(1)).squeeze(1)
        gae_lambda = float(getattr(config, "pg_gae_lambda", -1.0) or -1.0)
        if gae_lambda >= 0.0:
            # M5/E4: bootstrap inside the episode instead of using the terminal
            # return for every decision (λ=1 reproduces ``G − V`` exactly).
            adv = gae_advantages(store, index, value, values, gae_lambda)
            extra["gae_lambda"] = gae_lambda
        else:
            adv = values - value.detach()          # terminal return minus baseline
        # Normalise only when there is real spread: a batch drawn from a handful of
        # games often has a ~0 std, and dividing by it produced NaN/huge gradients
        # on the first round (2026-10-20). Clamp as a second safety net.
        if getattr(config, "pg_advantage_norm", True) and adv.numel() > 1:
            std = adv.std()
            if torch.isfinite(std) and float(std) > 1e-3:
                adv = (adv - adv.mean()) / (std + 1e-6)
        adv = adv.clamp(-5.0, 5.0)
        # Mask padded options: log_softmax gives -inf there and 0 * -inf = NaN
        # (this is exactly what produced the first-round NaN, 2026-10-20).
        safe = torch.where(option_mask, logp, torch.zeros_like(logp))
        entropy = -(safe.exp() * safe).sum(dim=-1).mean()
        policy_loss = -(chosen * adv).mean() - float(config.pg_entropy) * entropy
        extra["entropy"] = float(entropy.item())
        extra["adv_mean"] = float(adv.mean().item())
    else:
        raise ValueError(f"unknown loss kind: {loss_kind!r}")
    mse = _value_loss(value, values, config, model)
    if getattr(config, "critic_only", False):
        # Fit the value head by itself (BC corpus, policy frozen): the calibrated
        # critic GAE needs. The policy loss is still computed above for logging so
        # the report shows the actor is untouched, but it contributes no gradient.
        policy_loss = policy_loss.detach()
    if anchor is not None and getattr(config, "pg_anchor_kl", 0.0):
        # Trust region around the warm-started policy: KL(pi || pi_anchor) over the
        # *legal* options only. Both log-softmaxes are masked the same way, because
        # padded logits are -inf and 0 * -inf would be NaN.
        with torch.no_grad():
            anchor_out = anchor(tokens, token_mask, options, option_mask)
            anchor_logits = anchor_out[0] if isinstance(anchor_out, tuple) else anchor_out
            logp_anchor = F.log_softmax(anchor_logits, dim=-1)
            logp_anchor = torch.where(option_mask, logp_anchor, torch.zeros_like(logp_anchor))
        logp_student = F.log_softmax(logits, dim=-1)
        logp_student = torch.where(option_mask, logp_student, torch.zeros_like(logp_student))
        kl = (logp_student.exp() * (logp_student - logp_anchor)).sum(dim=-1).mean()
        policy_loss = policy_loss + float(config.pg_anchor_kl) * kl
        extra["kl"] = float(kl.item())
    if getattr(config, "freeze_critic", False) and loss_kind == "pg":
        # The critic was fitted separately (see ``--critic-only``); PG must not
        # keep training it, or the baseline drifts off calibration again (W1-B:
        # BC 3.3pp band -> 13.1pp after one PG round).
        loss = policy_loss + value_coef * mse.detach()
    else:
        loss = policy_loss + value_coef * mse
    with torch.no_grad():
        acc = (logits.argmax(dim=-1) == teacher).float().mean()
    return loss, {"ce": float(policy_loss.item()), "value": float(mse.item()),
                  "acc": float(acc.item()), **extra}


@torch.no_grad()
def evaluate(model, store, config, device):
    model.eval()
    if len(store) == 0:
        return {"ce": 0.0, "value": 0.0, "acc": 0.0, "n": 0}
    n = len(store)
    agg: dict[str, float] = {}
    for start in range(0, n, config.batch_size):
        index = list(range(start, min(start + config.batch_size, n)))
        _, info = run_batch(model, store, index, device, config.value_coef, config)
        for key, val in info.items():
            agg[key] = agg.get(key, 0.0) + float(val) * len(index)
    for key in agg:
        agg[key] /= n
    agg["n"] = n
    model.train()
    return agg


@dataclass
class Config:
    epochs: int = 30
    lr: float = 1e-3
    batch_size: int = 128
    value_coef: float = 0.5
    weight_decay: float = 0.0
    seed: int = 0
    device: str = "cpu"
    log_every: int = 1
    # P0: save the best-validation checkpoint, not only the last epoch. Selection
    # defaults to val_ce (lower is better); val_acc is available for diagnostics
    # but is *not* a strength signal (A2: 0.866 val_acc / 0.266 engine).
    save_best: bool = False
    select_metric: str = "val_ce"
    best_path: str | None = None
    best_epoch: int = -1
    best_metric: float | None = None
    # "ce" = behaviour cloning (default); "pg" = REINFORCE with the value
    # baseline on self-play data (see the online-RL section below).
    loss: str = "ce"
    # --- H3 value calibration -------------------------------------------------
    # "mse"  = historical regression on the episode score (default);
    # "brier"= same target but for a sigmoid value head (proper scoring rule);
    # "bce"  = cross entropy in probability space (log-clamped).
    # ``value_smooth`` pulls the 0/1 targets towards 0.5 (label smoothing), which
    # also fights the optimistic bias a plain MSE head develops.
    value_loss: str = "mse"
    value_smooth: float = 0.0
    # --- online RL (policy gradient on self-play data) -------------------------
    # ``loss="pg"`` treats the stored ``teacher_index`` as the *action sampled by the
    # current policy* (collect with ``neural:<ckpt>#t=<temp>``) and does REINFORCE
    # with the value head as baseline:  -(log pi(a|s) * (G - V(s))) - c * H(pi).
    # This is on-policy, unlike AWR on expert data (which was neutral-to-harmful).
    pg_entropy: float = 0.01
    pg_advantage_norm: bool = True
    # KL anchor to the *initial* (warm-started) policy: ``+ c * KL(pi || pi_init)``.
    # A 1-epoch PG round at lr 3e-5 moves the policy by ~10pp of win rate between
    # seeds (measured 2026-11-20: +0.015 vs -0.128 on the same data). The anchor is
    # the standard variance reducer: it keeps the update inside the trust region of
    # the teacher, so a 2-3pp feature effect is not buried in run-to-run noise.
    # 0 = off (historical behaviour, bit-identical).
    pg_anchor_kl: float = 0.0
    # --- game-level batching (variance reduction, failures/010) ----------------
    # 0 = historical sample batching (``batch_size`` samples per step, ~5 games).
    # >0 = whole-game batches of at least ``batch_games`` games (capped by
    # ``batch_samples_cap`` samples). This is the "per-batch >=50 games" arm of the
    # lower-variance update: the episode return is constant inside a game, so only
    # a multi-game batch gives the advantage estimator real spread.
    batch_games: int = 0
    batch_samples_cap: int = 8192
    grad_clip: float = 0.0     # 0 = off; PG rounds use 1.0
    # --- M5/E4: credit assignment ---------------------------------------------
    # ``-1`` = off (advantage is the terminal return minus V, the historical D31
    # update). ``0..1`` = GAE(λ) inside the episode, where λ=1 reproduces the
    # historical advantage exactly and λ<1 trades bias for variance. Requires
    # whole-game batches (``batch_games > 0``) because it needs game boundaries.
    pg_gae_lambda: float = -1.0
    # Fit only the value head (policy frozen). Run this on a BC store to obtain a
    # calibrated critic before a GAE round (W1-B gate in ``docs/PLAYBOOK.md`` §7.9).
    critic_only: bool = False
    # Do not update the value head during PG (use the separately fitted critic).
    freeze_critic: bool = False
    # --- D30 privileged critic -------------------------------------------------
    # ``privileged`` trains the value head on the god's-eye state (never the
    # actor: logits stay a function of the public observation alone). The flag is
    # only meaningful when the model was built with ``privileged_dim > 0``; the
    # dropout mirrors the model config and is recorded for audit.
    privileged: bool = False
    privileged_dropout: float = 0.1
    # --- history channel -------------------------------------------------------
    # The model flag lives in its config (``history_branch``); this record is for
    # the JSON report and for wiring ``config_for_encoder(..., history=...)``.
    # Off by default: a historyless corpus and every pre-change checkpoint behave
    # exactly as before.
    history_branch: bool = False


def train(
    train_store: Store,
    val_store: Store,
    model,
    config: Config,
    *,
    encoder_config: dict[str, Any] | None = None,
):
    torch.manual_seed(config.seed)
    model.to(config.device)
    model.train()
    if getattr(config, "privileged", False):
        priv_dim = int(getattr(model.config, "privileged_dim", 0) or 0)
        if priv_dim == 0:
            raise ValueError(
                "Config(privileged=True) but the model was built without a privileged "
                "critic (privileged_dim == 0); build it with config_for_encoder(..., "
                "privileged=True)"
            )
        n_priv = train_store.n_privileged()
        print(
            f"[train] privileged critic: dim={priv_dim} "
            f"train_with_priv={n_priv}/{len(train_store)} "
            f"dropout={config.privileged_dropout}",
            flush=True,
        )
    anchor = None
    if getattr(config, "pg_gae_lambda", -1.0) is not None and float(config.pg_gae_lambda) >= 0.0:
        if config.loss != "pg":
            raise ValueError("pg_gae_lambda is only defined for --loss pg")
        if not getattr(config, "batch_games", 0):
            raise ValueError(
                "pg_gae_lambda needs whole-game batches (--batch-games > 0): the "
                "bootstrap segment boundaries come from the game keys"
            )
        print(
            f"[train] GAE(λ={float(config.pg_gae_lambda)}) credit assignment "
            f"(λ=1 ≡ the historical terminal-return advantage)",
            flush=True,
        )
    if getattr(config, "critic_only", False):
        print("[train] critic-only fit: policy parameters are frozen", flush=True)
    if getattr(config, "freeze_critic", False) and config.loss == "pg":
        print("[train] PG with a frozen critic (separately fitted baseline)", flush=True)
    if getattr(config, "pg_anchor_kl", 0.0):
        if config.loss != "pg":
            raise ValueError("pg_anchor_kl is only defined for --loss pg")
        import copy as _copy

        anchor = _copy.deepcopy(model).to(config.device).eval()
        for parameter in anchor.parameters():
            parameter.requires_grad_(False)
        print(
            f"[train] KL anchor to the warm-start policy: coef={config.pg_anchor_kl}",
            flush=True,
        )
    opt = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    n = len(train_store)
    order0 = list(range(n))
    import random as _random

    rng = _random.Random(config.seed)
    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_score: float | None = None
    t0 = time.perf_counter()
    for epoch in range(config.epochs):
        agg = {"loss": 0.0, "ce": 0.0, "value": 0.0, "acc": 0.0}
        nb = 0
        if getattr(config, "batch_games", 0):
            # Whole-game batches: the episode return is constant inside a game, so
            # only a multi-game batch gives the PG advantage real spread (the
            # historical 256-sample batch was ~5 games -> seed-to-seed ±10pp).
            batches = game_batches(
                train_store,
                int(config.batch_games),
                max_samples=int(getattr(config, "batch_samples_cap", 8192)),
                rng=rng,
            )
        else:
            order = list(order0)
            rng.shuffle(order)
            batches = (
                order[start : start + config.batch_size]
                for start in range(0, n, config.batch_size)
            )
        for index in batches:
            if not index:
                continue
            opt.zero_grad(set_to_none=True)
            loss, info = run_batch(model, train_store, index, config.device, config.value_coef, config, anchor=anchor)
            loss.backward()
            if getattr(config, "grad_clip", 0.0):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.grad_clip))
            opt.step()
            agg["loss"] += float(loss.item())
            for k in ("ce", "value", "acc", "kl"):
                if k in info:
                    agg[k] = agg.get(k, 0.0) + info[k]
            nb += 1
        for k in agg:
            agg[k] /= max(1, nb)
        row = {"epoch": epoch, **{k: round(v, 5) for k, v in agg.items()}}
        if val_store is not None and len(val_store):
            v = evaluate(model, val_store, config, config.device)
            row["val_ce"] = round(v["ce"], 5)
            row["val_acc"] = round(v["acc"], 4)
            row["val_value"] = round(v["value"], 5)
            row["val_n"] = int(v.get("n", 0))
            for extra in ("q_mse", "w_mean", "w_max"):
                if extra in v:
                    row[f"val_{extra}"] = round(float(v[extra]), 5)
            metric = row.get(config.select_metric)
            if metric is not None:
                lower_is_better = config.select_metric in ("val_ce", "val_value")
                improved = best_score is None or (
                    float(metric) < best_score if lower_is_better else float(metric) > best_score
                )
                if improved:
                    best_score = float(metric)
                    config.best_epoch = int(epoch)
                    config.best_metric = float(metric)
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
        history.append(row)
        if config.log_every and (epoch % config.log_every == 0 or epoch == config.epochs - 1):
            print(f"[train] {json.dumps(row)}", flush=True)
    if config.save_best and best_state is not None and config.best_path:
        # Preserve the last-epoch weights, save the best snapshot, then restore
        # the last-epoch weights so the caller's normal "save final" path is
        # unchanged.
        last_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        try:
            model.load_state_dict(best_state)
            ensure_dir(Path(config.best_path).parent)
            model.save(
                config.best_path,
                encoder_config=with_history_flag(
                    encoder_config, store_history_flag(train_store)
                ),
            )
        finally:
            model.load_state_dict(last_state)
            model.train()
    return history, round(time.perf_counter() - t0, 1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replays", nargs="*", default=None)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--val-every", type=int, default=10, help="every Nth game seed -> val (0=no val)")
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)
    p.add_argument("--max-val", type=int, default=None, help="cap the val store used for scoring")
    p.add_argument("--train-limit", type=int, default=None, help="cap train store after load (nested subsets)")
    p.add_argument("--arch", choices=["cvpn", "transformer"], default="cvpn")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--privileged", action="store_true",
                   help="D30: train the value head on the god's-eye privileged state "
                        "(critic only; the actor sees the public observation alone)")
    p.add_argument("--privileged-dropout", type=float, default=0.1,
                   help="probability of using the learned null privileged embedding per sample")
    p.add_argument("--history-branch", action="store_true",
                   help="pool the encoder's history token rows separately and add them through a "
                        "zero-initialised projection (off keeps the public mean-pool, which "
                        "excludes history rows). The historical all-token mean-pool diluted a "
                        "warm-started policy (0.871 -> 0.368), hence this separate branch.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None, help="checkpoint .pt path")
    p.add_argument("--report", default=None, help="aggregate report .json path")
    p.add_argument("--save-best", action="store_true",
                   help="save the best-validation checkpoint in addition to the last epoch")
    p.add_argument("--select-metric", choices=["val_ce", "val_acc"], default="val_ce",
                   help="validation metric for --save-best (lower val_ce / higher val_acc)")
    p.add_argument("--best-out", default=None,
                   help="best checkpoint path (default: <out>.best.pt)")
    p.add_argument(
        "--store-cache",
        default=None,
        help="cache the compact tensor store as a .pt (reused across runs; skips JSON re-parse)",
    )
    p.add_argument(
        "--build-only",
        action="store_true",
        help="build/save the store cache and exit (no training)",
    )
    return p


def load_or_build_store(args):
    if args.store_cache:
        import os

        if os.path.exists(args.store_cache):
            print(f"[store] loading cache {args.store_cache}", flush=True)
            payload = torch.load(args.store_cache, map_location="cpu", weights_only=False)
            return payload["train"], payload["val"], payload["meta"], True
    if not args.replays:
        raise SystemExit("provide --replays or an existing --store-cache")
    train_store, val_store, meta = load_store(
        args.replays,
        seed_start=args.seed_start,
        val_every=args.val_every,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        device=args.device,
    )
    if args.store_cache:
        ensure_dir(Path(args.store_cache).parent)
        torch.save({"train": train_store, "val": val_store, "meta": meta}, args.store_cache)
        print(f"[store] wrote cache {args.store_cache}", flush=True)
    return train_store, val_store, meta, False


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # P0: seed before constructing the model (the historical order let the model
    # initialise from the process RNG, so same --seed meant different weights).
    torch.manual_seed(int(args.seed))
    encoder = default_encoder()
    train_store, val_store, meta, _cached = load_or_build_store(args)
    if args.build_only:
        print(f"[store] built train={len(train_store)} val={len(val_store)} (build-only)", flush=True)
        return 0
    if args.train_limit is not None and args.train_limit < len(train_store):
        train_store = train_store.subset(list(range(args.train_limit)))
    if args.max_val is not None and len(val_store) > args.max_val:
        val_store = val_store.subset(list(range(args.max_val)))
    print(f"[store] train={len(train_store)} val={len(val_store)} meta={meta}", flush=True)
    stamp = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    if args.out:
        out = Path(args.out)
        ensure_dir(out.parent)
    else:
        out = Path("data/checkpoints") / f"{stamp}_bc_scale.pt"
        ensure_dir(out.parent)
    best_out = Path(args.best_out) if args.best_out else out.with_name(
        f"{out.stem}.best{out.suffix or '.pt'}"
    )
    if args.arch == "transformer":
        cfg = transformer_config_for_encoder(
            encoder, d_model=args.d_model,
            n_layers=args.n_layers, n_heads=args.n_heads,
            privileged=args.privileged, privileged_dropout=args.privileged_dropout,
            history=args.history_branch,
        )
        model = TransformerCVPN(cfg)
    else:
        cfg = config_for_encoder(
            encoder, d_model=args.d_model,
            privileged=args.privileged, privileged_dropout=args.privileged_dropout,
            history=args.history_branch,
        )
        model = CVPN(cfg)
    has_history = store_history_flag(train_store)
    meta.setdefault("has_history", has_history)
    print(f"[store] history channel present in tokens: {has_history}", flush=True)
    print(
        f"[store] history branch: {bool(getattr(model.config, 'history_branch', False))}",
        flush=True,
    )
    config = Config(
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        seed=args.seed, device=args.device, weight_decay=args.weight_decay,
        save_best=args.save_best,
        select_metric=args.select_metric,
        best_path=str(best_out) if args.save_best else None,
        privileged=bool(args.privileged and getattr(model, "has_privileged", False)),
        privileged_dropout=args.privileged_dropout,
        history_branch=bool(getattr(model.config, "history_branch", False)),
    )
    history, train_seconds = train(
        train_store, val_store, model, config,
        encoder_config=encoder.to_dict(),
    )
    model.save(
        str(out), encoder_config=with_history_flag(encoder.to_dict(), has_history)
    )
    report = {
        "kind": "bc_scale",
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "arch": args.arch,
        "d_model": args.d_model,
        "has_history": has_history,
        "history_branch": bool(getattr(model.config, "history_branch", False)),
        "config": asdict(config),
        "store": meta,
        "n_train": len(train_store),
        "n_val": len(val_store),
        "n_privileged": train_store.n_privileged(),
        "n_missing_privileged": len(train_store) - train_store.n_privileged(),
        "privileged_dim": int(getattr(model.config, "privileged_dim", 0) or 0),
        "train_seconds": train_seconds,
        "history": history,
        "checkpoint": str(out),
        "best_checkpoint": str(best_out) if args.save_best else None,
        "best_epoch": config.best_epoch,
        "best_metric": config.best_metric,
        "engine_lock": load_engine_lock(),
        "runtime": runtime_metadata(),
    }
    if args.report:
        rp = Path(args.report)
        ensure_dir(rp.parent)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] ckpt={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
