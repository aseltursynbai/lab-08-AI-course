"""Training without resume reproduces run_q_learning bit for bit."""

import numpy as np
import pytest

from shoplearn import GAMMA
from shoplearn.lab08_core import run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, Trainer


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table ``run_q_learning`` ends with (it does not return it, so we catch it)."""
    seen = {}

    def spy(q, *args):
        seen["q"] = q
        q_update(q, *args)

    run_q_learning(settings.params(), GAMMA, days, settings.seed, epsilon_greedy, spy,
                   settings.alpha, settings.half_life, settings.epsilon)
    return seen["q"]


@pytest.mark.parametrize("settings, days", [
    (Settings(fee=0, seed=0), 1),
    (Settings(fee=200, seed=3), 100),
    (Settings(fee=200, seed=3), 250),
    (Settings(fee=500, seed=7, alpha=0.3, half_life=float("inf"), epsilon=0.0), 333),
    (Settings(fee=50, seed=1, alpha=1.0, half_life=10.0, epsilon=1.0), 1000),
])
def test_fresh_training_matches_run_q_learning(settings, days):
    trainer = Trainer.fresh(settings)
    trainer.train(days)
    assert trainer.days_trained == days
    np.testing.assert_array_equal(trainer.q, reference_q(settings, days))


def test_training_in_pieces_in_memory_matches_one_go():
    settings = Settings(fee=200, seed=5)
    one_go = Trainer.fresh(settings)
    one_go.train(450)
    pieces = Trainer.fresh(settings)
    for days in (1, 99, 100, 37, 213):
        pieces.train(days)
    np.testing.assert_array_equal(pieces.q, one_go.q)
