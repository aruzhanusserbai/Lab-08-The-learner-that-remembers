"""Q-learning that can stop after any day and continue later.

The loop in ``train`` is the loop of ``lab08_core.run_q_learning``, line for line. The
difference is that everything the loop touches lives in a ``Session`` object instead of in local
variables, so it can be written to a checkpoint and read back:

* the table ``q`` and the visit counts (they set the step size),
* the shop: stock on the shelf, day of the 100-day episode, state of the demand generator,
* the agent's own random generator (exploration).

With all of that restored, day ``A + 1`` after a resume is computed from exactly the same numbers
as day ``A + 1`` of one long run, so the final table is the same bit for bit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What fixes a training run. Two sessions may share a checkpoint only if these agree."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        """Reject values the assignment does not allow."""
        problems = settings_problems(self.fee, self.seed, self.alpha, self.half_life, self.epsilon)
        if problems:
            raise ValueError("; ".join(problems))

    @property
    def params(self) -> ShopParams:
        """The shop: the Lab 07 defaults with this delivery fee."""
        return ShopParams(order_fixed_cost=self.fee)


def settings_problems(fee: object, seed: object, alpha: object, half_life: object,
                      epsilon: object) -> list[str]:
    """Every rule of the assignment that these values break (empty if none)."""
    problems = []
    if not _is_int(fee) or fee < 0:
        problems.append(f"fee must be an integer >= 0, got {fee!r}")
    if not _is_int(seed) or seed < 0:
        problems.append(f"seed must be an integer >= 0, got {seed!r}")
    if not _is_real(alpha) or not 0 < alpha <= 1:
        problems.append(f"alpha must be in (0, 1], got {alpha!r}")
    if not _is_real(half_life) or math.isnan(half_life) or half_life <= 0:
        problems.append(f"half-life must be > 0 (inf allowed), got {half_life!r}")
    if not _is_real(epsilon) or not 0 <= epsilon <= 1:
        problems.append(f"epsilon must be in [0, 1], got {epsilon!r}")
    return problems


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass
class Session:
    """Everything training needs to continue, as live objects.

    Attributes:
        settings: Fee, seed and the learning settings.
        days_trained: Days learned so far, over all program runs.
        q: The table, shape (11, 11), ``-inf`` on orders that do not fit.
        visits: How often each (stock, order) pair has been updated; sets the step size.
        env: The shop, in the middle of its current 100-day episode.
        agent_rng: The generator ``epsilon_greedy`` draws from.
    """

    settings: Settings
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator

    @property
    def mask(self) -> np.ndarray:
        """Which orders fit for each stock level."""
        return legal_mask(self.settings.params)


def new_session(settings: Settings) -> Session:
    """Day 0, set up exactly as ``run_q_learning`` sets itself up."""
    params = settings.params
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    env.reset(seed=env_seed)
    return Session(settings, 0, q, visits, env, agent_rng)


def train(session: Session, days: int) -> None:
    """Live ``days`` more days in the shop, learning from each one. Changes ``session`` in place."""
    if days < 1:
        raise ValueError("days must be at least 1")
    s = session.settings
    q, visits, env, rng, mask = session.q, session.visits, session.env, session.agent_rng, session.mask
    state = env.get_state()["stock"]  # the stock the agent sees this morning
    for _ in range(days):
        action = int(epsilon_greedy(q, state, s.epsilon, mask, rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[state, action] / s.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # seed=None keeps the demand stream going
    session.days_trained += days
