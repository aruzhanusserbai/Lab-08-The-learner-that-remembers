"""My three functions from Lab 07, with the signatures lab08_core expects.

* ``bellman_backup`` is the one-step lookahead that value iteration repeats.
* ``epsilon_greedy`` picks the order Q-learning tries on a day.
* ``q_update`` moves one entry of the table towards what that day suggests.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (shape: states x actions)."""
    expected_next = (p_next @ v).T      # average value of tomorrow, for every (s, a)
    q = reward + gamma * expected_next  # today's reward + discounted tomorrow
    return q


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    legal = np.flatnonzero(mask[state])            # orders that fit on the shelf today
    if rng.random() < epsilon:                     # explore: a random legal order
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])  # exploit: the best-looking legal order


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    best_next = np.max(q[next_state][mask[next_state]])      # best legal Q tomorrow
    target = reward + gamma * best_next                      # what this one day suggests
    q[state, action] += alpha * (target - q[state, action])  # move a step alpha toward it
