"""Convert policy tables between our rank-based infosets and OpenSpiel's.

Used only for verification (tests) and for building the CFR+ opponent.
"""
from __future__ import annotations

import numpy as np
import pyspiel
from open_spiel.python import policy as os_policy

from . import game
from .env import LeducEnv


def load_game():
    return pyspiel.load_game("leduc_poker")


def infoset_mapping(game_os=None) -> dict[str, int]:
    """OpenSpiel information_state_string -> our infoset index.

    Walks OpenSpiel's tree and our environment side by side."""
    game_os = game_os or load_game()
    mapping: dict[str, int] = {}

    def walk(state, env, deal):
        if state.is_terminal():
            return
        if state.is_chance_node():
            for card, _ in state.chance_outcomes():
                walk(state.child(card), env, deal + [card])
            return
        if env is None:
            env = LeducEnv()
            env.deal[:2] = deal[:2]
        if len(deal) == 3:
            env = env.clone()
            env.deal[2] = deal[2]
        p = state.current_player()
        mapping[state.information_state_string(p)] = env.info_index(p)
        for a in state.legal_actions():
            child = env.clone()
            child.step(a)
            walk(state.child(a), child, deal)

    walk(game_os.new_initial_state(), None, [])
    return mapping


def to_openspiel(table: np.ndarray, game_os=None) -> os_policy.TabularPolicy:
    game_os = game_os or load_game()
    pol = os_policy.TabularPolicy(game_os)
    mapping = infoset_mapping(game_os)
    for key, row in pol.state_lookup.items():
        pol.action_probability_array[row] = table[mapping[key]]
    return pol


def from_openspiel(pol: os_policy.TabularPolicy, game_os=None) -> np.ndarray:
    """Average the suit variants of each OpenSpiel infoset into our table."""
    game_os = game_os or load_game()
    mapping = infoset_mapping(game_os)
    T = np.zeros((game.NUM_INFOSETS, game.NUM_ACTIONS))
    n = np.zeros(game.NUM_INFOSETS)
    for key, i in mapping.items():
        T[i] += pol.action_probability_array[pol.state_lookup[key]]
        n[i] += 1
    return T / n[:, None]
