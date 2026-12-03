"""The training loop must give the table run_q_learning gives, and splitting it must not matter."""

import numpy as np
import pytest

import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, new_session, train


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table lab08_core.run_q_learning ends with (it only returns the policy, so we catch q)."""
    caught = {}

    def update(q, *args):
        caught["q"] = q
        q_update(q, *args)

    core.run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, update,
                        settings.alpha, settings.half_life, settings.epsilon)
    return caught["q"]


@pytest.mark.parametrize("settings, days", [
    (Settings(fee=0, seed=0), 1),
    (Settings(fee=200, seed=3), 250),
    (Settings(fee=50, seed=7, alpha=0.3, half_life=float("inf"), epsilon=0.1), 1000),
    (Settings(fee=500, seed=1, epsilon=1.0), 333),
])
def test_matches_run_q_learning_bit_for_bit(settings, days):
    session = new_session(settings)
    train(session, days)
    assert np.array_equal(session.q, reference_q(settings, days))
    assert session.days_trained == days


@pytest.mark.parametrize("split", [[1, 1], [99, 1], [100, 100], [37, 263, 1, 199]])
def test_training_in_pieces_equals_one_go(split):
    settings = Settings(fee=200, seed=5)
    pieces = new_session(settings)
    for days in split:
        train(pieces, days)
    whole = new_session(settings)
    train(whole, sum(split))
    assert np.array_equal(pieces.q, whole.q)
    assert np.array_equal(pieces.visits, whole.visits)


def test_illegal_orders_stay_minus_infinity():
    session = new_session(Settings(fee=0, seed=0))
    train(session, 500)
    assert np.all(session.q[~session.mask] == -np.inf)
    assert np.all(np.isfinite(session.q[session.mask]))


@pytest.mark.parametrize("bad", [
    dict(fee=-1, seed=0), dict(fee=0, seed=-1), dict(fee=0, seed=0, alpha=0.0),
    dict(fee=0, seed=0, alpha=1.5), dict(fee=0, seed=0, half_life=0.0),
    dict(fee=0, seed=0, half_life=float("nan")), dict(fee=0, seed=0, epsilon=-0.1),
    dict(fee=0, seed=0, epsilon=1.1), dict(fee=1.5, seed=0),
])
def test_settings_reject_values_outside_the_allowed_range(bad):
    with pytest.raises(ValueError):
        Settings(**bad)
