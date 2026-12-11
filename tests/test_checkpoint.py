"""The part that remembers: a checkpoint round trip loses nothing."""

import copy
import json

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, Trainer


@pytest.mark.parametrize("first, second", [(1, 1), (37, 263), (100, 100), (99, 1), (250, 750)])
@pytest.mark.parametrize("settings", [
    Settings(fee=200, seed=4),
    Settings(fee=0, seed=11, alpha=0.7, half_life=float("inf"), epsilon=0.05),
])
def test_save_load_continue_equals_one_go(tmp_path, settings, first, second):
    one_go = Trainer.fresh(settings)
    one_go.train(first + second)

    part = Trainer.fresh(settings)
    part.train(first)
    checkpoint.save(part, tmp_path / "a.json")
    resumed = checkpoint.load(tmp_path / "a.json")
    resumed.train(second)

    assert resumed.days_trained == first + second
    np.testing.assert_array_equal(resumed.q, one_go.q)
    np.testing.assert_array_equal(resumed.visits, one_go.visits)
    assert resumed.env.get_state() == one_go.env.get_state()
    assert resumed.agent_rng.bit_generator.state == one_go.agent_rng.bit_generator.state


def test_resume_does_not_replay(tmp_path, monkeypatch):
    trainer = Trainer.fresh(Settings(fee=200, seed=0))
    trainer.train(500)
    checkpoint.save(trainer, tmp_path / "c.json")
    resumed = checkpoint.load(tmp_path / "c.json")
    steps = []
    real_step = resumed.env.step
    monkeypatch.setattr(resumed.env, "step", lambda a: steps.append(a) or real_step(a))
    resumed.train(3)
    assert len(steps) == 3


def test_round_trip_is_exact(tmp_path):
    trainer = Trainer.fresh(Settings(fee=150, seed=2))
    trainer.train(123)
    checkpoint.save(trainer, tmp_path / "c.json")
    again = checkpoint.load(tmp_path / "c.json")
    assert checkpoint.to_dict(again) == checkpoint.to_dict(trainer)
    assert np.isneginf(again.q[~again.mask]).all()


def _saved(tmp_path):
    trainer = Trainer.fresh(Settings(fee=200, seed=1))
    trainer.train(150)
    path = tmp_path / "c.json"
    checkpoint.save(trainer, path)
    return path, json.loads(path.read_text())


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        checkpoint.load(tmp_path / "nope.json")


@pytest.mark.parametrize("keep", [0, 1, 50, 0.5, 0.99])
def test_truncated_file(tmp_path, keep):
    path, _ = _saved(tmp_path)
    text = path.read_text()
    cut = int(len(text) * keep) if isinstance(keep, float) else keep
    path.write_text(text[:cut])
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def test_edited_value_is_caught_by_checksum(tmp_path):
    path, data = _saved(tmp_path)
    data["body"]["q"][0][0] += 1.0
    path.write_text(json.dumps(data))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_unknown_version(tmp_path):
    path, data = _saved(tmp_path)
    data["version"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(CheckpointError, match="version"):
        checkpoint.load(path)


def test_not_a_checkpoint(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"hello": 1}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(path)


@pytest.mark.parametrize("mutate", [
    lambda b: b["q"].pop(),
    lambda b: b["q"][10].__setitem__(5, 1.0),        # value on an order that does not fit
    lambda b: b["visits"][0].__setitem__(0, -1),
    lambda b: b["env"].__setitem__("stock", 99),
    lambda b: b["agent_rng"].__setitem__("state", "x"),
    lambda b: b["settings"].__setitem__("alpha", 2.0),
    lambda b: b.pop("days_trained"),
])
def test_inconsistent_body_with_valid_checksum(tmp_path, mutate):
    path, data = _saved(tmp_path)
    body = copy.deepcopy(data["body"])
    mutate(body)
    data["body"] = body
    data["sha256"] = checkpoint._body_hash(body)
    path.write_text(json.dumps(data))
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def test_failed_save_keeps_old_file(tmp_path, monkeypatch):
    path, _ = _saved(tmp_path)
    before = path.read_bytes()
    trainer = checkpoint.load(path)
    monkeypatch.setattr(checkpoint.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        checkpoint.save(trainer, path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["c.json"]
