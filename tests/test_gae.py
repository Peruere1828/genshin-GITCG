"""GAE(λ) credit assignment inside an episode (M5/E4).

Rewards are 0 until the game ends and then equal the episode score, so the
advantage has a closed form per game: ``δ_t = V_{t+1} − V_t`` with
``δ_T = G − V_T``, and ``A_t = Σ_{k≥t} λ^{k−t} δ_k``. λ=1 must reproduce the
historical ``G − V_t`` exactly, λ=0 must collapse to the one-step TD residual,
and nothing may leak across the boundary between two games in the same batch.
"""

from __future__ import annotations

import pytest
import torch

from scripts.train_bc_scale import Config, Store, gae_advantages, game_blocks, run_batch
from train.model import CVPN, CVPNConfig


def _store(games: list[list[float]], actions: list[int] | None = None) -> Store:
    """``games`` = one list of per-sample episode returns per game (constant inside)."""
    keys = []
    values = []
    for seed, returns in enumerate(games):
        for step, value in enumerate(returns):
            keys.append(("deck", "opp", seed, step))
            values.append(value)
    n = len(keys)
    return Store(
        tokens=[torch.zeros(2, 4) for _ in range(n)],
        options=[torch.tensor([[0.0, 1.0], [1.0, 0.0]]) for _ in range(n)],
        teacher=(actions or [0] * n)[:n],
        value=values,
        keys=keys,
    )


def test_blocks_split_on_game_boundaries():
    store = _store([[1.0] * 3, [0.0] * 2, [1.0] * 4])
    assert game_blocks(store, list(range(len(store)))) == [(0, 3), (3, 5), (5, 9)]


def test_lambda_one_reproduces_the_terminal_return_advantage():
    store = _store([[1.0] * 3, [0.0] * 2])
    values = torch.tensor([0.2, 0.4, 0.6, 0.3, 0.5])
    returns = torch.tensor(store.value)
    adv = gae_advantages(store, list(range(len(store))), values, returns, lam=1.0)
    assert torch.allclose(adv, returns - values, atol=1e-6)


def test_lambda_zero_is_the_one_step_td_residual():
    store = _store([[1.0] * 3, [0.0] * 2])
    values = torch.tensor([0.2, 0.4, 0.6, 0.3, 0.5])
    returns = torch.tensor(store.value)
    adv = gae_advantages(store, list(range(len(store))), values, returns, lam=0.0)
    assert torch.allclose(adv[:2], torch.tensor([0.2, 0.2]), atol=1e-6)   # V_{t+1}−V_t
    assert adv[2].item() == pytest.approx(1.0 - 0.6)                     # G − V_T
    assert adv[3].item() == pytest.approx(0.2)                           # next game
    assert adv[4].item() == pytest.approx(0.0 - 0.5)                     # returns 0


def test_no_leak_across_game_boundary_and_positive_ordering():
    store = _store([[1.0] * 2, [0.0] * 2])
    values = torch.tensor([0.0, 0.0, 0.0, 0.0])
    returns = torch.tensor(store.value)
    adv = gae_advantages(store, list(range(4)), values, returns, lam=0.95)
    # game 1 only ever sees its own return: with V≡0, A_t = G·Σ λ^k > 0 for all t
    assert (adv[:2] > 0).all()
    # ...and the losing game's advantage is exactly 0 — nothing leaks from the win
    assert torch.allclose(adv[2:], torch.zeros(2))
    # earlier decisions discount the terminal reward more: |A_0| = λ·G < A_T = G
    assert adv[0].item() == pytest.approx(0.95, abs=1e-6)
    assert adv[1].item() == pytest.approx(1.0, abs=1e-6)


def test_gae_between_mc_and_td():
    store = _store([[1.0] * 4])
    values = torch.tensor([0.1, 0.2, 0.3, 0.9])
    returns = torch.tensor(store.value)
    mc = gae_advantages(store, [0, 1, 2, 3], values, returns, lam=1.0)
    gae = gae_advantages(store, [0, 1, 2, 3], values, returns, lam=0.5)
    assert not torch.allclose(mc, gae)
    assert torch.all(gae.abs() <= mc.abs() + 1e-5)   # shrinkage, not amplification


def test_pg_run_batch_uses_gae_and_accepts_a_frozen_critic():
    store = _store([[1.0] * 3, [0.0] * 3], actions=[0, 1, 0, 1, 0, 1])
    torch.manual_seed(0)
    model = CVPN(CVPNConfig(token_dim=4, option_dim=2, d_model=8, option_hidden=8, value_hidden=8))
    cfg = Config(loss="pg", batch_games=2, pg_gae_lambda=0.95, pg_entropy=0.01,
                 pg_advantage_norm=True, freeze_critic=True, value_coef=1.0)
    loss, info = run_batch(model, store, list(range(6)), "cpu", 1.0, cfg)
    assert torch.isfinite(loss)
    assert info["gae_lambda"] == 0.95
    # frozen critic: no gradient reaches the value head
    loss.backward()
    assert model.value_head[0].weight.grad is None
    assert model.option_scorer[0].weight.grad is not None


def test_critic_only_freezes_the_policy():
    store = _store([[1.0] * 2, [0.0] * 2], actions=[0, 1, 0, 1])
    torch.manual_seed(0)
    model = CVPN(CVPNConfig(token_dim=4, option_dim=2, d_model=8, option_hidden=8, value_hidden=8))
    cfg = Config(loss="pg", batch_games=2, critic_only=True, value_coef=1.0)
    loss, _ = run_batch(model, store, list(range(4)), "cpu", 1.0, cfg)
    loss.backward()
    assert model.value_head[0].weight.grad is not None
    assert model.option_scorer[0].weight.grad is None
    # ...and the shared trunk the actor reads must not move either (the 2026-11-29
    # bug: a "critic-only" fit rewrote the policy via the shared representation)
    assert model.token_proj[0].weight.grad is None
    assert model.option_proj[0].weight.grad is None
