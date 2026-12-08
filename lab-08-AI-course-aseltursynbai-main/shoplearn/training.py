"""Q-learning that can stop after any day and continue later as if it had never stopped.

The loop is the loop of ``lab08_core.run_q_learning``, step for step. The difference is that
everything the loop carries from one day to the next lives in a ``Trainer`` object, so it can be
written to a checkpoint and read back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from shoplearn import GAMMA
from shoplearn.lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update


@dataclass(frozen=True)
class Settings:
    """What defines one learning run. Fixed for the whole life of a checkpoint."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def params(self) -> ShopParams:
        """The shop with this delivery fee."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class Trainer:
    """Everything the next day of learning depends on.

    Attributes:
        settings: Fee, seed and learning settings.
        env: The shop, including its demand generator and the day of the episode.
        agent_rng: The agent's own generator (exploration).
        q: The table, ``-inf`` on orders that do not fit.
        visits: How often each (state, action) pair was updated; sets the step size.
        days_trained: Days of experience over all sessions.
    """

    settings: Settings
    env: InventoryEnv
    agent_rng: np.random.Generator
    q: np.ndarray
    visits: np.ndarray
    days_trained: int = 0
    mask: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.mask = legal_mask(self.env.params)

    @classmethod
    def fresh(cls, settings: Settings) -> "Trainer":
        """Day 0: seeds split exactly as ``run_q_learning`` splits them."""
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        env = InventoryEnv(settings.params())
        mask = legal_mask(env.params)
        q = np.zeros(mask.shape)
        q[~mask] = -np.inf
        env.reset(seed=env_seed)
        return cls(settings, env, np.random.default_rng(agent_seed), q,
                   np.zeros(mask.shape), 0)

    @property
    def state(self) -> int:
        """The stock the agent sees this morning (the shop's own current stock)."""
        return int(self.env.get_state()["stock"])

    def train(self, days: int) -> None:
        """Live ``days`` more days in the shop, updating ``q`` after each one."""
        s = self.settings
        state = self.state
        for _ in range(days):
            action = int(epsilon_greedy(self.q, state, s.epsilon, self.mask, self.agent_rng))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = s.alpha / (1.0 + self.visits[state, action] / s.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step, GAMMA, self.mask)
            state = next_state
            if terminated or truncated:
                state, _ = self.env.reset()  # seed=None keeps the demand stream going
            self.days_trained += 1


def check_settings(settings: Settings) -> None:
    """Raise ``ValueError`` naming the first setting outside its allowed range."""
    if settings.fee < 0:
        raise ValueError(f"fee must be an integer >= 0, got {settings.fee}")
    if settings.seed < 0:
        raise ValueError(f"seed must be an integer >= 0, got {settings.seed}")
    if not (0.0 < settings.alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {settings.alpha}")
    if math.isnan(settings.half_life) or settings.half_life <= 0:
        raise ValueError(f"half-life must be > 0 (inf allowed), got {settings.half_life}")
    if not (0.0 <= settings.epsilon <= 1.0):
        raise ValueError(f"epsilon must be in [0, 1], got {settings.epsilon}")
