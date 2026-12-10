"""The part that remembers: save, load, resume, and refuse broken files."""

import json

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, new_session, train


@pytest.fixture
def trained():
    session = new_session(Settings(fee=200, seed=4, half_life=float("inf")))
    train(session, 150)  # stops mid-episode: day 50 of the second 100-day episode
    return session


def test_round_trip_keeps_everything(tmp_path, trained):
    path = tmp_path / "a.ckpt"
    checkpoint.save(trained, path)
    back = checkpoint.load(path)
    assert back.settings == trained.settings
    assert back.days_trained == 150
    assert np.array_equal(back.q, trained.q)  # bit for bit, -inf included
    assert np.array_equal(back.visits, trained.visits)
    assert back.env.get_state() == trained.env.get_state()
    assert back.agent_rng.bit_generator.state == trained.agent_rng.bit_generator.state


@pytest.mark.parametrize("first, second", [(1, 1), (50, 50), (100, 1), (150, 850), (999, 2)])
def test_resume_from_file_equals_one_long_run(tmp_path, first, second):
    settings = Settings(fee=200, seed=11)
    session = new_session(settings)
    train(session, first)
    checkpoint.save(session, tmp_path / "c.ckpt")
    resumed = checkpoint.load(tmp_path / "c.ckpt")
    train(resumed, second)

    whole = new_session(settings)
    train(whole, first + second)
    assert np.array_equal(resumed.q, whole.q)


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        checkpoint.load(tmp_path / "nope.ckpt")


def test_truncated_file(tmp_path, trained):
    path = tmp_path / "t.ckpt"
    checkpoint.save(trained, path)
    text = path.read_text()
    path.write_text(text[: len(text) // 2])
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_edited_value_fails_checksum(tmp_path, trained):
    path = tmp_path / "e.ckpt"
    checkpoint.save(trained, path)
    doc = json.loads(path.read_text())
    doc["payload"]["days_trained"] = 1
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_unknown_version(tmp_path, trained):
    path = tmp_path / "v.ckpt"
    checkpoint.save(trained, path)
    doc = json.loads(path.read_text())
    doc["version"] = 99
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="version"):
        checkpoint.load(path)


def test_not_a_checkpoint(tmp_path):
    path = tmp_path / "x.ckpt"
    path.write_text('{"hello": 1}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(path)


def test_consistent_checksum_but_nonsense_inside(tmp_path, trained):
    """A file with a valid checksum but an impossible table is still refused."""
    path = tmp_path / "n.ckpt"
    checkpoint.save(trained, path)
    doc = json.loads(path.read_text())
    doc["payload"]["q"][10][5] = 1.0  # stock 10 cannot order 5
    doc["sha256"] = checkpoint._digest(doc["payload"])
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="does not fit"):
        checkpoint.load(path)


def test_failed_save_leaves_no_file(tmp_path, trained):
    target = tmp_path / "missing_dir" / "a.ckpt"
    with pytest.raises(CheckpointError):
        checkpoint.save(trained, target)
    assert not target.exists()
