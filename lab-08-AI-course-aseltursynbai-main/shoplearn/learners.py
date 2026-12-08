"""The three learning functions, taken unchanged from my Lab 07 notebook (lab07_three_routes.ipynb).

Signatures are fixed by the assignment; ``shoplearn.lab08_core`` drives them.
"""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (shape: states x actions)."""
    return reward + gamma * np.einsum('ast,t->sa', p_next, v)


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    if rng.random() < epsilon:
        return int(rng.choice(np.flatnonzero(mask[state])))
    return int(np.argmax(np.where(mask[state], q[state], -np.inf)))


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    target = reward + gamma * np.max(q[next_state][mask[next_state]])
    q[state, action] += alpha * (target - q[state, action])
