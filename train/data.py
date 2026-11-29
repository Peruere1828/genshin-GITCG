"""Replay data collection for CVPN training (PLAN.md WS3/WS6).

Collects decision samples by playing games with a *teacher* policy (a scripted
expert) and encoding each decision context with
``reps.observation_encoder``. The teacher's chosen action is stored as an option
**index** (positional), not a low-level code, so samples are unaffected by the
process-global action-code assignment (AGENTS.md "重放确定性坑").
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from common.seeding import derive_seed
from envs.decks import deck_spec
from envs.match import run_match
from envs.policy import Policy, build_policy
from eval.stats import outcome_score
from reps.history import MatchHistory
from reps.observation_encoder import (
    DEFINITION_SCALE,
    BeliefTarget,
    EncodedObservation,
    TokenObservationEncoder,
    definition_feature_indices,
)


@dataclass
class Sample:
    observation: EncodedObservation
    teacher_index: int
    value_target: float
    request_type: str
    step_index: int
    deck: str
    opponent: str
    @property
    def n_options(self) -> int:
        return len(self.observation.option_features)

class _CaptureTeacher:
    """Wrap a policy and record ``(built_context, chosen_code, history)`` per decision.

    ``history`` is the snapshot taken **before** this decision is appended (the
    match runner records it after ``choose`` returns), so the captured history
    matches what the policy itself observed at inference time.
    """

    def __init__(self, inner: Policy, history: MatchHistory | None = None) -> None:
        self.inner = inner
        self.name = f"capture:{getattr(inner, 'name', '?')}"
        self.history = history
        self.items: list[tuple[object, int, tuple[Any, ...]]] = []

    def choose(self, built) -> int:
        code = int(self.inner.choose(built))
        snapshot = self.history.snapshot() if self.history is not None else ()
        self.items.append((built, code, snapshot))
        return code


def collect_samples(
    deck: str,
    opponent: str,
    seeds: Sequence[int],
    *,
    encoder: TokenObservationEncoder,
    teacher_spec: str | None = None,
    opponent_spec: str | None = None,
    capture_targets: bool = True,
    include_history: bool = True,
) -> list[Sample]:
    """Collect teacher-labelled samples for ``deck`` (player 0) vs ``opponent``.

    With ``capture_targets`` (default) the match runs with a god-view
    ``full_state`` so the encoder can fill the *label* fields
    (``belief_target`` / ``privileged_state``) from the true state; agent
    observations still come from the masked ``player_view`` (no leak). Pass
    ``False`` for the legacy zeros-target format.

    With ``include_history`` (default) the match records every decision into a
    :class:`reps.history.MatchHistory` and each sample is encoded with the
    history *preceding* it, exactly as inference does. ``False`` keeps the old
    historyless dataset (and skips the MatchHistory allocation).
    """
    samples: list[Sample] = []
    for seed in seeds:
        history = MatchHistory() if include_history else None
        teacher = build_policy(
            teacher_spec or f"expert:{deck}", seed=derive_seed(seed, "p0", deck), role="p0"
        )
        capture = _CaptureTeacher(teacher, history=history)
        opp = build_policy(
            opponent_spec or f"expert:{opponent}",
            seed=derive_seed(seed, "p1", opponent),
            role="p1",
        )
        record = run_match(
            deck_spec(deck),
            deck_spec(opponent),
            capture,
            opp,
            seed=int(seed),
            full_state_for_agents=capture_targets,
            history=history,
        )
        if record.error:
            continue
        value = outcome_score(record.winner, 0)
        for built, code, hist in capture.items:
            context = built.context
            codes = list(int(c) for c in context.legal_low_level_codes)
            if int(code) not in codes:
                continue
            index = codes.index(int(code))
            observation = encoder.encode_context(
                context, history=hist, include_training_targets=capture_targets
            )
            if not observation.option_features:
                continue
            samples.append(
                Sample(
                    observation=observation,
                    teacher_index=index,
                    value_target=value,
                    request_type=context.request_type.value,
                    step_index=context.step_index,
                    deck=deck,
                    opponent=opponent,
                )
            )
    return samples


def sample_stats(samples: Sequence[Sample]) -> dict:
    n = len(samples)
    if n == 0:
        return {"n": 0}
    sizes = sorted(s.n_options for s in samples)
    wins = sum(1 for s in samples if s.value_target == 1.0)
    return {
        "n": n,
        "mean_options": sum(sizes) / n,
        "max_options": sizes[-1],
        "distinct_request_types": sorted({s.request_type for s in samples}),
        "win_fraction": wins / n,
    }


# --------------------------------------------------------------------------- #
# serialization (cluster data plane: CPU nodes collect -> storage -> GPU nodes train)
# --------------------------------------------------------------------------- #
# Two on-disk formats share the same line-per-game task-record envelope (A6):
#   * ``jsonl``   -- the historical format: every dense array is a JSON list;
#   * ``compact`` -- dense float arrays are packed into a base64 binary buffer
#     (fp16 by default) carrying an explicit shape, which cuts file size and the
#     parent-side JSON churn. ``observation_from_payload`` auto-detects per field,
#     so readers never need to know which format a file used.
COMPACT_FORMATS = ("jsonl", "compact")
DEFAULT_COMPACT_DTYPE = "float16"
_DENSE_KEY = "__dense__"
_NUMPY_DTYPES = {"float16": np.float16, "float32": np.float32}


def _dtype_array(dtype: str):
    try:
        return _NUMPY_DTYPES[str(dtype)]
    except KeyError as exc:  # pragma: no cover - CLI constrains the choices
        raise ValueError(
            f"unsupported compact dtype {dtype!r}; expected one of {sorted(_NUMPY_DTYPES)}"
        ) from exc


def is_dense_payload(value: Any) -> bool:
    """True when ``value`` is a compact dense-array envelope (base64 + shape)."""
    return isinstance(value, dict) and _DENSE_KEY in value


def _pack_dense(values: Any, dtype: str) -> dict[str, Any]:
    """Pack a 1D/2D numeric sequence into a base64 binary buffer + shape."""
    arr = np.asarray(values, dtype=_dtype_array(dtype))
    return {
        _DENSE_KEY: str(dtype),
        "shape": [int(v) for v in arr.shape],
        "data": base64.b64encode(arr.tobytes()).decode("ascii"),
    }


def _unpack_dense(payload: dict[str, Any]):
    arr = np.frombuffer(
        base64.b64decode(payload["data"]), dtype=_dtype_array(payload[_DENSE_KEY])
    )
    shape = payload.get("shape")
    if shape:
        arr = arr.reshape([int(v) for v in shape])
    return arr


def _is_uniform_2d(rows: Any) -> bool:
    if not isinstance(rows, (list, tuple)):
        return False
    if not rows:
        return True
    if not isinstance(rows[0], (list, tuple)):
        return False
    width = len(rows[0])
    return all(isinstance(row, (list, tuple)) and len(row) == width for row in rows)


def _encode_2d(rows: Any, dtype: str) -> Any:
    """Compact-encode a 2D float matrix (falls back to lists if ragged/empty)."""
    if not rows:
        return []
    if _is_uniform_2d(rows):
        return _pack_dense(rows, dtype)
    return [list(row) for row in rows]


def _encode_1d(values: Any, dtype: str) -> Any:
    """Compact-encode a 1D float vector (empty stays an empty list)."""
    values = list(values)
    if not values:
        return []
    return _pack_dense(values, dtype)


def _as_float_1d(value: Any) -> tuple[float, ...]:
    if is_dense_payload(value):
        return tuple(float(v) for v in _unpack_dense(value).reshape(-1))
    return tuple(float(v) for v in value)


def _as_float_2d(value: Any) -> tuple[tuple[float, ...], ...]:
    if is_dense_payload(value):
        arr = _unpack_dense(value)
        return tuple(tuple(float(v) for v in row) for row in arr.reshape(len(arr), -1))
    return tuple(tuple(float(v) for v in row) for row in value)


def definition_ids_for_features(
    features: Sequence[Sequence[float]], index: int
) -> list[int]:
    """Recover exact integer definition ids from one feature column.

    The encoder writes ``definition_id / 400000``; in float32 (or in the
    float64 Python lists produced by the encoder) ``round(x * SCALE)`` is
    lossless for every id the game currently uses. These ids are stored beside
    compact float16 payloads because fp16 quantisation is **not** reversible for
    six-digit card ids (A2 post-mortem, 2026-10-27).
    """
    ids: list[int] = []
    for row in features:
        if 0 <= int(index) < len(row):
            value = float(row[int(index)])
            ids.append(int(round(value * DEFINITION_SCALE)) if value > 0.0 else 0)
        else:
            ids.append(0)
    return ids


def _definition_indices(payload: dict[str, Any]) -> tuple[int, int]:
    stored = payload.get("definition_indices")
    if isinstance(stored, (list, tuple)) and len(stored) == 2:
        return int(stored[0]), int(stored[1])
    return definition_feature_indices()


def _apply_definition_ids(
    rows: Sequence[Sequence[float]], ids: Sequence[int], index: int
) -> tuple[tuple[float, ...], ...]:
    """Overwrite one column with ``id / SCALE`` reconstructed from exact ids."""
    repaired = [list(row) for row in rows]
    for row, definition_id in zip(repaired, ids):
        if 0 <= int(index) < len(row):
            row[int(index)] = float(int(definition_id)) / DEFINITION_SCALE
    return tuple(tuple(row) for row in repaired)


def _apply_definition_ids_array(array: np.ndarray, ids: Sequence[int], index: int) -> np.ndarray:
    """In-place integer-id repair for a 2D numpy feature matrix."""
    if array.ndim != 2 or not 0 <= int(index) < array.shape[1]:
        return array
    for row, definition_id in zip(array, ids):
        row[int(index)] = float(int(definition_id)) / DEFINITION_SCALE
    return array


def repair_observation_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a feature payload whose definition columns are exact integers.

    New compact payloads carry ``token_definition_ids``/``option_definition_ids``
    (int lists) beside the fp16 buffers. Store builders that bypass
    ``observation_from_payload`` can call this to repair those columns without
    materialising the full dataclass. Legacy payloads (no id fields) pass
    through unchanged.
    """
    if not payload.get("token_definition_ids") and not payload.get("option_definition_ids"):
        return payload
    token_index, option_index = _definition_indices(payload)
    repaired = dict(payload)
    if payload.get("token_definition_ids") is not None:
        if is_dense_payload(payload["token_features"]):
            tokens = _unpack_dense(payload["token_features"]).astype(np.float32)
        else:
            tokens = np.asarray(payload["token_features"], dtype=np.float32)
        repaired["token_features"] = _apply_definition_ids_array(
            tokens, payload["token_definition_ids"], token_index
        )
    if payload.get("option_definition_ids") is not None:
        if is_dense_payload(payload["option_features"]):
            options = _unpack_dense(payload["option_features"]).astype(np.float32)
        else:
            options = np.asarray(payload["option_features"], dtype=np.float32)
        repaired["option_features"] = _apply_definition_ids_array(
            options, payload["option_definition_ids"], option_index
        )
    return repaired


def observation_to_payload(
    observation: EncodedObservation,
    *,
    format: str = "jsonl",
    compact_dtype: str = DEFAULT_COMPACT_DTYPE,
    include_privileged_state: bool = True,
    include_definition_ids: bool = True,
) -> dict[str, Any]:
    """JSON-serializable payload for an ``EncodedObservation``.

    ``format="jsonl"`` (default) is the lossless historical representation (dense
    arrays as JSON lists) -- byte-for-byte compatible with pre-A6 replays.
    ``format="compact"`` replaces the dense float fields (``token_features``,
    ``option_features``, the belief histograms and, unless disabled,
    ``privileged_state``) with base64 fp16/fp32 buffers. Int/bool fields and the
    record envelope are unchanged, so the game is still one JSONL line.

    Compact payloads also carry exact integer definition ids (and the resolved
    column indices) beside the fp16 buffers. fp16 cannot represent
    ``definition_id / 400000`` reversibly for six-digit card ids, which silently
    corrupted the A2 identity-embedding corpus; the int columns make the
    identity recoverable without switching the whole payload to fp32.
    """
    belief = observation.belief_target
    payload: dict[str, Any] = {
        "token_features": [list(row) for row in observation.token_features],
        "token_mask": list(observation.token_mask),
        "opponent_token_mask": list(observation.opponent_token_mask),
        "option_features": [list(row) for row in observation.option_features],
        "option_mask": list(observation.option_mask),
        "low_level_action_codes": list(observation.low_level_action_codes),
        "low_to_high_codes": list(observation.low_to_high_codes),
        "high_level_mask": list(observation.high_level_mask),
        "privileged_state": list(observation.privileged_state),
        "belief_target": {
            "hand_histogram": list(belief.hand_histogram),
            "hand_size": float(belief.hand_size),
            "remaining_deck_histogram": list(belief.remaining_deck_histogram),
            "burst_ready_count": float(belief.burst_ready_count),
            "group_hand_presence": list(belief.group_hand_presence),
            "group_remaining_deck_presence": list(belief.group_remaining_deck_presence),
        },
        "opponent_tag_id": int(observation.opponent_tag_id),
        "opponent_entity_id": int(observation.opponent_entity_id),
        "opponent_deck_id": int(observation.opponent_deck_id),
    }
    if format == "jsonl":
        return payload
    if format != "compact":  # pragma: no cover - validated by callers/CLI
        raise ValueError(f"unknown payload format {format!r}; expected {COMPACT_FORMATS}")

    payload["token_features"] = _encode_2d(observation.token_features, compact_dtype)
    payload["option_features"] = _encode_2d(observation.option_features, compact_dtype)
    if include_definition_ids:
        token_index, option_index = definition_feature_indices()
        payload["token_definition_ids"] = definition_ids_for_features(
            observation.token_features, token_index
        )
        payload["option_definition_ids"] = definition_ids_for_features(
            observation.option_features, option_index
        )
        payload["definition_indices"] = [int(token_index), int(option_index)]
    if include_privileged_state:
        payload["privileged_state"] = _encode_1d(observation.privileged_state, compact_dtype)
    else:
        payload.pop("privileged_state", None)
    payload["belief_target"] = {
        "hand_histogram": _encode_1d(belief.hand_histogram, compact_dtype),
        "hand_size": float(belief.hand_size),
        "remaining_deck_histogram": _encode_1d(belief.remaining_deck_histogram, compact_dtype),
        "burst_ready_count": float(belief.burst_ready_count),
        "group_hand_presence": _encode_1d(belief.group_hand_presence, compact_dtype),
        "group_remaining_deck_presence": _encode_1d(
            belief.group_remaining_deck_presence, compact_dtype
        ),
    }
    return payload


def observation_from_payload(payload: dict[str, Any]) -> EncodedObservation:
    """Rebuild an ``EncodedObservation`` from either format (auto-detected).

    Compact payloads written by the current collector carry exact integer
    definition ids; they overwrite the fp16-quantised definition columns so the
    identity is recovered losslessly. Legacy payloads without those fields pass
    through unchanged (and remain subject to fp16 id loss).
    """
    belief = payload["belief_target"]
    token_features = _as_float_2d(payload["token_features"])
    option_features = _as_float_2d(payload["option_features"])
    token_index, option_index = _definition_indices(payload)
    if payload.get("token_definition_ids") is not None:
        token_features = _apply_definition_ids(
            token_features, payload["token_definition_ids"], token_index
        )
    if payload.get("option_definition_ids") is not None:
        option_features = _apply_definition_ids(
            option_features, payload["option_definition_ids"], option_index
        )
    return EncodedObservation(
        token_features=token_features,
        token_mask=tuple(bool(v) for v in payload["token_mask"]),
        opponent_token_mask=tuple(bool(v) for v in payload["opponent_token_mask"]),
        option_features=option_features,
        option_mask=tuple(bool(v) for v in payload["option_mask"]),
        low_level_action_codes=tuple(int(v) for v in payload["low_level_action_codes"]),
        low_to_high_codes=tuple(int(v) for v in payload["low_to_high_codes"]),
        high_level_mask=tuple(bool(v) for v in payload["high_level_mask"]),
        privileged_state=_as_float_1d(payload.get("privileged_state", ())),
        belief_target=BeliefTarget(
            hand_histogram=_as_float_1d(belief["hand_histogram"]),
            hand_size=float(belief["hand_size"]),
            remaining_deck_histogram=_as_float_1d(belief["remaining_deck_histogram"]),
            burst_ready_count=float(belief["burst_ready_count"]),
            group_hand_presence=_as_float_1d(belief["group_hand_presence"]),
            group_remaining_deck_presence=_as_float_1d(
                belief["group_remaining_deck_presence"]
            ),
        ),
        opponent_tag_id=int(payload["opponent_tag_id"]),
        opponent_entity_id=int(payload["opponent_entity_id"]),
        opponent_deck_id=int(payload["opponent_deck_id"]),
    )


def sample_to_payload(
    sample: Sample,
    *,
    format: str = "jsonl",
    compact_dtype: str = DEFAULT_COMPACT_DTYPE,
    include_privileged_state: bool = True,
    include_definition_ids: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "observation": observation_to_payload(
            sample.observation,
            format=format,
            compact_dtype=compact_dtype,
            include_privileged_state=include_privileged_state,
            include_definition_ids=include_definition_ids,
        ),
        "teacher_index": int(sample.teacher_index),
        "value_target": float(sample.value_target),
        "request_type": sample.request_type,
        "step_index": int(sample.step_index),
        "deck": sample.deck,
        "opponent": sample.opponent,
    }
    return payload


def sample_from_payload(payload: dict[str, Any]) -> Sample:
    return Sample(
        observation=observation_from_payload(payload["observation"]),
        teacher_index=int(payload["teacher_index"]),
        value_target=float(payload["value_target"]),
        request_type=payload["request_type"],
        step_index=int(payload["step_index"]),
        deck=payload["deck"],
        opponent=payload["opponent"],
    )


def write_samples_jsonl(
    path: str | Path,
    samples: Sequence[Sample],
    *,
    format: str = "jsonl",
    compact_dtype: str = DEFAULT_COMPACT_DTYPE,
    include_privileged_state: bool = True,
) -> int:
    """Append flat per-sample JSONL records; return the count written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for sample in samples:
            payload = sample_to_payload(
                sample,
                format=format,
                compact_dtype=compact_dtype,
                include_privileged_state=include_privileged_state,
            )
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(samples)


def iter_samples_jsonl(path: str | Path) -> Iterator[Sample]:
    """Yield samples from a flat per-sample JSONL file (ignores torn lines)."""
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield sample_from_payload(json.loads(line))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                # ``ValueError`` covers a corrupt compact payload: a bad base64
                # buffer raises ``binascii.Error`` (a ``ValueError`` subclass) and
                # a bad ``shape`` makes ``_unpack_dense``'s ``reshape`` raise
                # ``ValueError``. A single torn/corrupt line must be skipped, not
                # abort the whole load.
                continue


def load_samples(path: str | Path) -> list[Sample]:
    """Load samples from a flat JSONL file *or* a replay dir of task records."""
    path = Path(path)
    if path.is_dir():
        return load_replay_samples(path)
    return list(iter_samples_jsonl(path))


# --------------------------------------------------------------------------- #
# task-record format used by the resumable collector (one line = one game)
# --------------------------------------------------------------------------- #
def iter_task_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield complete task records, skipping a torn trailing line and blanks."""
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn/partial line -> treat that task as not done
            yield record


def load_replay_samples(replay_dir: str | Path) -> list[Sample]:
    """Flatten a collector replay dir into samples (samples of every complete game)."""
    replay_dir = Path(replay_dir)
    samples: list[Sample] = []
    for record in iter_task_records(replay_dir / "samples.jsonl"):
        for payload in record.get("samples", []):
            samples.append(sample_from_payload(payload))
    return samples
