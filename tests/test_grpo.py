"""Group construction checks for the GRPO variants."""
import random

import numpy as np

from leduc import evaluate, game, grpo, opponents


def _deterministic(table):
    d = np.zeros_like(table)
    d[np.arange(len(table)), table.argmax(1)] = 1.0
    return d


def test_redraw_keeps_visible_cards():
    rnd = random.Random(0)
    for _ in range(200):
        deal = grpo.random_deal(rnd)
        for seat in (0, 1):
            for board_visible in (False, True):
                new = grpo.redraw_hidden(rnd, deal, seat, board_visible)
                assert new[seat] == deal[seat]
                if board_visible:
                    assert new[2] == deal[2]
                assert len(set(new)) == 3


def test_pi_group_removes_all_randomness_with_deterministic_players():
    """Same hidden cards + deterministic players => identical returns."""
    learner = _deterministic(evaluate.uniform_table() + np.random.default_rng(0).random((game.NUM_INFOSETS, 3)) * game.LEGAL_MASK)
    opp = _deterministic(opponents.rock())
    rnd = random.Random(0)
    cfg = grpo.Config(method="pi_group", decisions_per_update=2000)
    assert grpo.collect(cfg, learner.tolist(), opp.tolist(), rnd).zero_var_frac == 1.0
    cfg = grpo.Config(method="grpo", decisions_per_update=2000)
    assert grpo.collect(cfg, learner.tolist(), opp.tolist(), rnd).zero_var_frac < 0.6


def test_advantages_are_centred_per_group_and_budget_respected():
    rnd = random.Random(1)
    table = evaluate.uniform_table().tolist()
    for method, noise in [("grpo", 0), ("pi_group", 0), ("pi_branch", 0), ("pi_branch", 1)]:
        cfg = grpo.Config(method=method, pi_noise=noise, decisions_per_update=3000, n_hands=3)
        b = grpo.collect(cfg, table, table, rnd)
        assert b.decisions >= 3000
        sums = np.zeros(b.group.max() + 1)
        if method == "pi_branch":       # one trained decision per branch
            np.add.at(sums, b.group, b.adv)
            assert np.allclose(sums, 0)
        assert np.all(game.LEGAL_MASK[b.idx, b.act])
