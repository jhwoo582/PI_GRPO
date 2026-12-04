"""Checks for the hidden-opponent match setting and the PI luck correction."""
import random

import numpy as np

from holdem import game as hg
from holdem import match, rl


def test_equity_exact_on_river_and_symmetric():
    rnd = random.Random(0)
    for _ in range(50):
        d = hg.random_deal(rnd)
        me, op, board = d[0:2], d[2:4], d[4:9]
        e = match.equity(me, op, board, rnd)
        assert e in (0.0, 0.5, 1.0)
        assert abs(e + match.equity(op, me, board, rnd) - 1) < 1e-12
        turn = match.equity(me, op, board[:4], rnd)       # exact enumeration
        assert abs(turn + match.equity(op, me, board[:4], rnd) - 1) < 1e-12


def test_groups():
    rnd = random.Random(1)
    opps, deals, seat0, gid = match.make_groups("opp_deal", 3, 4, 5, rnd)
    for g in range(3):
        idx = np.where(gid == g)[0]
        assert len({opps[i] for i in idx}) == 1
        assert all(deals[i] == deals[idx[0]] for i in idx)
        assert len({seat0[i] for i in idx}) == 1
    opps, deals, _, gid = match.make_groups("opp", 3, 4, 5, rnd)
    idx = np.where(gid == 0)[0]
    assert len({opps[i] for i in idx}) == 1 and deals[idx[0]] != deals[idx[1]]


def test_advantages_centred_per_group_and_hand():
    rng = np.random.default_rng(0)
    R, L = rng.normal(size=(8, 5)), rng.normal(size=(8, 5))
    gid = np.repeat(np.arange(2), 4)
    for credit in ("rtg", "episode"):
        A = match.advantages(R, L, gid, credit)
        for g in range(2):
            assert np.allclose(A[gid == g].sum(0), 0)


def test_luck_has_zero_mean_and_reduces_variance():
    pol = rl.Policy(in_dim=match.INPUT_DIM)
    rnd = random.Random(2)
    M, n = 400, 5
    deals = [[hg.random_deal(rnd) for _ in range(n)] for _ in range(M)]
    ro = match.play_matches(pol, ["calling_station"] * M, deals, [i % 2 for i in range(M)],
                            random.Random(3), luck="all")
    L, r = ro.luck.ravel(), ro.reward.ravel()
    assert abs(L.mean()) < 3 * L.std() / np.sqrt(len(L))
    assert (r - L).var() < 0.6 * r.var()
