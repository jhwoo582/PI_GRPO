"""Our Leduc implementation must agree with OpenSpiel on every history."""
import pyspiel

from leduc import game
from leduc.env import LeducEnv


def _walk(os_state, env, deal, stats, os_to_ours):
    if os_state.is_terminal():
        assert env.is_terminal()
        assert tuple(os_state.returns()) == env.returns(), (os_state.history(), deal)
        stats["terminals"] += 1
        return
    if os_state.is_chance_node():
        for card, _ in os_state.chance_outcomes():
            _walk(os_state.child(card), env, deal + [card], stats, os_to_ours)
        return
    # Board card dealt before round 2 is the third chance outcome.
    full = deal + [None] * (3 - len(deal))
    p = os_state.current_player()
    if env is None:
        env = LeducEnv()
        env.deal[:2] = full[:2]
    if full[2] is not None:
        env.deal[2] = full[2]
    assert env.current_player == p
    assert tuple(os_state.legal_actions()) == env.legal_actions()
    key = os_state.information_state_string(p)
    ours = env.info_index(p)
    assert os_to_ours.setdefault(key, ours) == ours, key
    stats["decisions"] += 1
    for a in os_state.legal_actions():
        child_env = env.clone()
        child_env.step(a)
        _walk(os_state.child(a), child_env, deal, stats, os_to_ours)


def test_full_game_matches_openspiel():
    g = pyspiel.load_game("leduc_poker")
    stats = {"terminals": 0, "decisions": 0}
    os_to_ours = {}
    _walk(g.new_initial_state(), None, [], stats, os_to_ours)
    # every one of our rank-based infosets is reached
    assert set(os_to_ours.values()) == set(range(game.NUM_INFOSETS))
    # OpenSpiel separates suits (936 infosets); we merge suits only
    assert len(os_to_ours) == 936
    assert stats["terminals"] > 0
    print(stats, "our infosets", game.NUM_INFOSETS)


def test_env_privileged_and_fixed_deal():
    env = LeducEnv().reset(deal=(0, 3, 5))
    assert env.privileged() == {"cards": (0, 3), "board": 5}
    env.step(game.CALL); env.step(game.CALL)        # round 1 checked through
    assert env.board_visible()
    clone = env.clone()
    env.step(game.RAISE)
    assert clone.node != env.node and (clone.deal == env.deal).all()
