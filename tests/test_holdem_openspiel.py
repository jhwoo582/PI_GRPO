"""Our Limit Hold'em must agree with OpenSpiel universal_poker (ACPC rules)
on legal actions and payoffs, over many random games."""
import random

import pyspiel

from holdem import game as hg

PARAMS = {"betting": "limit", "numPlayers": 2, "numRounds": 4, "blind": "2 1",
          "raiseSize": "2 2 4 4", "firstPlayer": "2 1 1 1", "maxRaises": "3 4 4 4",
          "numSuits": 4, "numRanks": 13, "numHoleCards": 2, "numBoardCards": "0 3 1 1",
          "stack": "20000 20000"}
# OpenSpiel player 0 is the big blind (our seat 1), player 1 the small blind (our seat 0).
OS_OF_SEAT = {0: 1, 1: 0}


def test_random_games_match_openspiel():
    g_os = pyspiel.load_game("universal_poker", PARAMS)
    rnd = random.Random(0)
    n_showdown = n_fold = 0
    for _ in range(3000):
        deal = hg.random_deal(rnd)
        ours = hg.Game(deal)
        st = g_os.new_initial_state()
        chance = deal[2:4] + deal[0:2] + deal[4:9]     # BB hole, SB hole, board
        k = 0
        while not st.is_terminal():
            if st.is_chance_node():
                st.apply_action(chance[k])
                k += 1
                continue
            assert not ours.done
            assert st.current_player() == OS_OF_SEAT[ours.player]
            legal = [a for a, ok in enumerate(ours.legal_mask()) if ok]
            assert st.legal_actions() == legal, (st.history(), legal)
            a = rnd.choice(legal)
            st.apply_action(a)
            ours.step(a)
        assert ours.done
        r = st.returns()
        assert r[OS_OF_SEAT[0]] == ours.payoff(0) and r[OS_OF_SEAT[1]] == ours.payoff(1)
        if ours.folder >= 0:
            n_fold += 1
        else:
            n_showdown += 1
    assert n_showdown > 300 and n_fold > 300
