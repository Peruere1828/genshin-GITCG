"""Structured privileged state for the critic only (D30/PTIE, P2 of the 2026-11-29 plan).

`failures/008` tested a 1,022-dim god's-eye histogram and the value head did not
improve (val_value 0.1244 -> 0.1274): it memorises the god view instead of
generalising. Its own reopen condition asks for **structured** privileged inputs
(≤64 dims): threat cards, burst readiness, element chains — not raw histograms.

This module builds that vector: 41 dims of *decision-relevant hidden state*, all
derived from the acting player's own view plus the hidden hand/deck. It never
reaches the actor: `train/model.py` routes `privileged` into the value head only,
and `tests/test_privileged_critic.py` asserts the logits are unchanged.

Layout (41 = 10 + 10 + 6 + 6 + 9):

| block | dims | content |
|---|---|---|
| opponent hand by belief group | 10 | count / 5 cards |
| opponent remaining deck by belief group | 10 | count / 25 cards |
| self summary | 6 | hand/5, dice/8, burst-ready/3, alive/3, hp ratio, deck/25 |
| opponent summary | 6 | same six |
| opponent characters | 9 | (hp ratio, energy ratio, defeated) × 3 |

Groups come from `reps/belief_groups.toml` (human-authored, not simulator truth),
so the vector is stable across card-pool updates: a new card lands in an existing
group instead of adding a dimension.
"""

from __future__ import annotations

from .belief_groups import belief_groups, groups_for_card
from .schema import CharacterSnapshot, PlayerSnapshot, StateSnapshot

_MAX_HAND = 5.0
_MAX_DECK = 25.0
_MAX_DICE = 8.0
_CHARACTERS = 3
_SUMMARY_DIM = 6
_CHARACTER_DIM = 3


def _clip01(value: float) -> float:
    return 0.0 if value <= 0.0 else (1.0 if value >= 1.0 else value)


def _group_counts(cards, *, scale: float) -> list[float]:
    """Per-group card counts, normalised by ``scale`` (multi-group cards count in each)."""
    names = belief_groups()
    index = {name: position for position, name in enumerate(names)}
    counts = [0.0] * len(names)
    for card in cards:
        definition_id = int(getattr(card, "definition_id", card))
        for group in groups_for_card(definition_id):
            position = index.get(group)
            if position is not None:
                counts[position] += 1.0
    return [_clip01(count / scale) for count in counts]


def _burst_ready(characters) -> int:
    return sum(
        1
        for character in characters
        if not character.defeated
        and character.max_energy > 0
        and character.energy >= character.max_energy
    )


def _summary(player: PlayerSnapshot) -> list[float]:
    characters = player.characters
    alive = [character for character in characters if not character.defeated]
    total_health = sum(max(0, character.health) for character in alive)
    total_max = sum(max(1, character.max_health) for character in alive) or 1
    return [
        _clip01(len(player.hand_cards) / _MAX_HAND),
        _clip01(len(player.dice) / _MAX_DICE),
        _clip01(_burst_ready(characters) / float(_CHARACTERS)),
        _clip01(len(alive) / float(_CHARACTERS)),
        _clip01(total_health / total_max),
        _clip01(len(player.pile_cards) / _MAX_DECK),
    ]


def _character_block(characters) -> list[float]:
    block: list[float] = []
    for position in range(_CHARACTERS):
        if position < len(characters):
            character: CharacterSnapshot = characters[position]
            block.extend(
                [
                    _clip01(character.health / max(1, character.max_health)),
                    _clip01(character.energy / max(1, character.max_energy)),
                    1.0 if character.defeated else 0.0,
                ]
            )
        else:
            block.extend([0.0, 0.0, 1.0])
    return block


def structured_privileged_dim() -> int:
    return 2 * len(belief_groups()) + 2 * _SUMMARY_DIM + _CHARACTERS * _CHARACTER_DIM


def structured_privileged_state(
    state: StateSnapshot, *, acting_player: int
) -> tuple[float, ...]:
    """God's-eye vector for the critic, oriented to ``acting_player``.

    Everything here is either hidden (opponent hand/deck composition) or a
    redundant public summary; the actor never receives it (`privileged_dim` goes to
    the value head only, see ``train/model.py::CVPN._value_from``).
    """
    opponent = 1 - acting_player
    self_snapshot = state.players[acting_player]
    opp_snapshot = state.players[opponent]
    vector: list[float] = []
    vector.extend(_group_counts(opp_snapshot.hand_cards, scale=_MAX_HAND))
    vector.extend(_group_counts(opp_snapshot.pile_cards, scale=_MAX_DECK))
    vector.extend(_summary(self_snapshot))
    vector.extend(_summary(opp_snapshot))
    vector.extend(_character_block(opp_snapshot.characters))
    expected = structured_privileged_dim()
    if len(vector) != expected:  # a silent width change must fail, not reshape
        raise AssertionError(f"structured privileged width {len(vector)} != {expected}")
    return tuple(vector)
