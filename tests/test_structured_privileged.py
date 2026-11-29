"""P2 (2026-11-29): structured privileged state for the critic (≤64 dims).

`failures/008` rejected a 1,022-dim god's-eye histogram (the value head
memorised it). Its reopen condition asks for structured features — threat cards,
burst readiness, element/board state — and a width small enough to generalise.
These tests pin the width, the orientation (acting player vs opponent) and the
fact that the hidden hand moves the vector.
"""

from __future__ import annotations

import torch

from reps.belief_groups import belief_groups
from reps.observation_encoder import (
    TokenObservationEncoder,
    TokenObservationEncoderConfig,
)
from reps.privileged import structured_privileged_dim, structured_privileged_state
from reps.schema import CharacterSnapshot, EntitySnapshot, PlayerSnapshot, StateSnapshot
from train.model import CVPNConfig, config_for_encoder


def _character(definition_id: int, *, health: int = 10, energy: int = 0,
               max_energy: int = 3, defeated: bool = False) -> CharacterSnapshot:
    return CharacterSnapshot(
        id=definition_id,
        definition_id=definition_id,
        health=health,
        max_health=10,
        energy=energy,
        max_energy=max_energy,
        defeated=defeated,
        is_active=not defeated,
    )


def _player(hand: tuple[int, ...], deck: tuple[int, ...], characters) -> PlayerSnapshot:
    return PlayerSnapshot(
        active_character_id=characters[0].id if characters else None,
        characters=tuple(characters),
        combat_statuses=(),
        summons=(),
        supports=(),
        hand_cards=tuple(EntitySnapshot(id=int(card), definition_id=int(card)) for card in hand),
        pile_cards=tuple(EntitySnapshot(id=int(card), definition_id=int(card)) for card in deck),
        dice=(1,) * 8,
        declared_end=False,
        legend_used=False,
    )


def _state(*, hand=(214111,), deck=(215101,), opp_hand=(332002,)) -> StateSnapshot:
    mine = _player(hand, deck, [_character(1, energy=3), _character(2, defeated=True)])
    theirs = _player(opp_hand, tuple(), [_character(3, energy=0), _character(4, energy=3)])
    return StateSnapshot(
        phase="action", round_number=2, current_turn=0, winner=None, players=(mine, theirs)
    )


def test_width_is_small_and_matches_the_layout():
    expected = 2 * len(belief_groups()) + 12 + 9
    assert structured_privileged_dim() == expected
    assert expected <= 64
    vector = structured_privileged_state(_state(), acting_player=0)
    assert len(vector) == expected


def test_hidden_opponent_hand_moves_the_vector():
    """The whole point: the critic sees what the actor cannot."""
    base = structured_privileged_state(_state(opp_hand=(332002,)), acting_player=0)
    other = structured_privileged_state(_state(opp_hand=(214111, 214111)), acting_player=0)
    assert base != other
    burst_group = belief_groups().index("burst_finisher")
    draw_group = belief_groups().index("draw_or_search")
    # 214111 is a burst_finisher card, 332002 is draw_or_search
    assert other[burst_group] > base[burst_group]
    assert other[draw_group] < base[draw_group]


def test_vector_is_oriented_to_the_acting_player():
    state = _state()
    as_p0 = structured_privileged_state(state, acting_player=0)
    as_p1 = structured_privileged_state(state, acting_player=1)
    assert as_p0 != as_p1
    # the same physical state must give each player their own view
    summary = 2 * len(belief_groups())
    assert as_p0[summary:summary + 6] != as_p1[summary:summary + 6]


def test_values_stay_in_unit_range():
    vector = structured_privileged_state(_state(), acting_player=0)
    assert all(0.0 <= value <= 1.0 for value in vector)


def test_encoder_dim_switches_with_the_mode():
    config = TokenObservationEncoderConfig(
        card_vocabulary=(214111, 215101, 332002),
        character_vocabulary=(1, 2, 3, 4),
        privileged_mode="structured",
    )
    encoder = TokenObservationEncoder(config)
    assert encoder.privileged_state_dim == structured_privileged_dim()
    assert encoder.to_dict()["privileged_mode"] == "structured"
    # the actor width is untouched: only the critic input changed
    assert encoder.token_dim == 65 and encoder.option_dim == 68
    cfg = config_for_encoder(encoder, privileged=True)
    assert isinstance(cfg, CVPNConfig) and cfg.privileged_dim == structured_privileged_dim()
