"""Exact evaluation and best response must agree with OpenSpiel."""
import numpy as np
from open_spiel.python.algorithms import best_response, expected_game_score, exploitability

from leduc import evaluate, game, openspiel_bridge, opponents

G = openspiel_bridge.load_game()


def _random_table(seed):
    rng = np.random.default_rng(seed)
    T = rng.random((game.NUM_INFOSETS, game.NUM_ACTIONS)) * game.LEGAL_MASK
    return T / T.sum(1, keepdims=True)


def test_value_matches_openspiel():
    a, b = _random_table(0), _random_table(1)
    pa, pb = openspiel_bridge.to_openspiel(a, G), openspiel_bridge.to_openspiel(b, G)
    for seat in (0, 1):
        pols = [pa, pb] if seat == 0 else [pb, pa]
        ref = expected_game_score.policy_value(G.new_initial_state(), pols)[seat]
        assert np.isclose(evaluate.value(a, b, seat), ref), seat


def test_best_response_matches_openspiel():
    for opp in (evaluate.uniform_table(), opponents.rock(), _random_table(2)):
        pol = openspiel_bridge.to_openspiel(opp, G)
        for seat in (0, 1):
            ref = best_response.BestResponsePolicy(G, seat, pol).value(G.new_initial_state())
            ours, _ = evaluate.best_response(opp, seat)
            assert np.isclose(ours, ref), (seat, ours, ref)


def test_br_table_achieves_br_value():
    opp = opponents.maniac()
    v_br, table = evaluate.best_response(opp)
    assert np.isclose(evaluate.value(table, opp), v_br)


def test_exploitability_matches_openspiel():
    t = _random_table(3)
    ref = exploitability.exploitability(G, openspiel_bridge.to_openspiel(t, G))
    assert np.isclose(evaluate.exploitability(t), ref)
