"""The program, run as a stranger runs it: ``python -m shoplearn`` in a fresh process."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shoplearn import GAMMA
from shoplearn.lab08_core import ShopParams, run_value_iteration
from shoplearn.learners import bellman_backup

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=cwd,
                          capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})


def ok(*args, cwd):
    proc = run(*args, cwd=cwd)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def train(cwd, out, days, fee=200, seed=0, *extra):
    return ok("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra, cwd=cwd)


def evaluate(cwd, path):
    return json.loads(ok("evaluate", path, cwd=cwd))


def assert_failed_cleanly(proc, out_path=None):
    assert proc.returncode != 0
    assert proc.stderr.strip(), "a failure must say what is wrong on stderr"
    assert "Traceback" not in proc.stderr
    assert proc.stdout == ""
    if out_path is not None:
        assert not Path(out_path).exists(), "--out must not be written on failure"


# ---- train / resume / evaluate ---------------------------------------------------------------


@pytest.mark.parametrize("a, b", [(1, 299), (100, 200), (150, 150), (299, 1)])
def test_resume_gives_same_table_as_one_go(tmp_path, a, b):
    train(tmp_path, "full.json", a + b)
    train(tmp_path, "part.json", a)
    train(tmp_path, "part.json", b, 200, 0, "--resume", "part.json")   # --out == --resume
    full, part = evaluate(tmp_path, "full.json"), evaluate(tmp_path, "part.json")
    assert part["q_sha256"] == full["q_sha256"]
    assert part["days_trained"] == full["days_trained"] == a + b


def test_three_sessions_with_settings_repeated(tmp_path):
    flags = ("--alpha", "0.3", "--half-life", "inf", "--epsilon", "0.1")
    train(tmp_path, "full.json", 700, 50, 9, *flags)
    train(tmp_path, "s1.json", 250, 50, 9, *flags)
    train(tmp_path, "s2.json", 50, 50, 9, "--resume", "s1.json")           # saved values apply
    train(tmp_path, "s3.json", 400, 50, 9, "--resume", "s2.json", *flags)  # given and matching
    assert evaluate(tmp_path, "s3.json")["q_sha256"] == evaluate(tmp_path, "full.json")["q_sha256"]


def test_evaluate_output(tmp_path):
    train(tmp_path, "c.json", 500, 300, 4)
    out = ok("evaluate", "c.json", cwd=tmp_path)
    assert out.count("\n") == 1, "exactly one JSON object on stdout"
    report = json.loads(out)
    assert report["days_trained"] == 500 and report["fee"] == 300 and report["seed"] == 4
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert all(0 <= a <= 10 - s for s, a in enumerate(report["policy"]))
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    expected_opt = run_value_iteration(ShopParams(order_fixed_cost=300), GAMMA, bellman_backup)
    # score and optimum go through np.linalg.solve in lab08_core; its last bits depend on the
    # BLAS kernel of the machine, so they are compared to 1e-9, not bit for bit.
    assert report["optimum"] == pytest.approx(expected_opt.score, rel=1e-9)
    assert report["score"] <= report["optimum"] + 1e-6
    assert len(report["q_sha256"]) == 64


def test_q_sha256_follows_the_assignment_definition(tmp_path):
    from shoplearn import checkpoint
    train(tmp_path, "c.json", 123)
    q = checkpoint.load(tmp_path / "c.json").q
    assert q.shape == (11, 11) and np.isneginf(q[10, 1:]).all()
    want = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert evaluate(tmp_path, "c.json")["q_sha256"] == want


def test_same_command_same_output(tmp_path):
    train(tmp_path, "a.json", 400, 100, 3)
    train(tmp_path, "b.json", 400, 100, 3)
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert ok("evaluate", "a.json", cwd=tmp_path) == ok("evaluate", "b.json", cwd=tmp_path)


def test_compare(tmp_path):
    out = ok("compare", "--fee", 200, "--days", 300, "--n-seeds", 2, cwd=tmp_path)
    report = json.loads(out)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 300, 2)
    names = [r["route"] for r in report["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()
    assert out == ok("compare", "--fee", 200, "--days", 300, "--n-seeds", 2, cwd=tmp_path)


# ---- failures --------------------------------------------------------------------------------


@pytest.mark.parametrize("args", [
    ["train", "--days", 5, "--seed", 0, "--out", "o.json"],                 # --fee missing
    ["train", "--fee", 200, "--seed", 0, "--out", "o.json"],                # --days missing
    ["train", "--fee", 200, "--days", 5, "--out", "o.json"],                # --seed missing
    ["train", "--fee", -1, "--days", 5, "--seed", 0, "--out", "o.json"],
    ["train", "--fee", 2.5, "--days", 5, "--seed", 0, "--out", "o.json"],
    ["train", "--fee", 200, "--days", 0, "--seed", 0, "--out", "o.json"],
    ["train", "--fee", 200, "--days", 5, "--seed", -3, "--out", "o.json"],
    ["train", "--fee", 200, "--days", 5, "--seed", 0, "--out", "o.json", "--alpha", 0],
    ["train", "--fee", 200, "--days", 5, "--seed", 0, "--out", "o.json", "--alpha", 1.01],
    ["train", "--fee", 200, "--days", 5, "--seed", 0, "--out", "o.json", "--alpha", "nan"],
    ["train", "--fee", 200, "--days", 5, "--seed", 0, "--out", "o.json", "--half-life", 0],
    ["train", "--fee", 200, "--days", 5, "--seed", 0, "--out", "o.json", "--half-life", "-inf"],
    ["train", "--fee", 200, "--days", 5, "--seed", 0, "--out", "o.json", "--epsilon", -0.1],
    ["train", "--fee", 200, "--days", 5, "--seed", 0, "--out", "o.json", "--epsilon", 1.5],
    ["compare", "--fee", 200, "--days", 10, "--n-seeds", 1],
    ["compare", "--fee", 200, "--n-seeds", 2],
    ["evaluate"],
    [],
])
def test_bad_arguments(tmp_path, args):
    assert_failed_cleanly(run(*args, cwd=tmp_path), tmp_path / "o.json")


@pytest.mark.parametrize("flag, value", [
    ("--fee", 201), ("--seed", 1), ("--alpha", 0.4), ("--half-life", 60), ("--epsilon", 0.3),
])
def test_resume_mismatch(tmp_path, flag, value):
    train(tmp_path, "c.json", 50)
    args = {"--fee": 200, "--seed": 0, flag: value}
    extra = [x for k, v in args.items() if k not in ("--fee", "--seed") for x in (k, v)]
    proc = run("train", "--fee", args["--fee"], "--days", 5, "--seed", args["--seed"],
               "--resume", "c.json", "--out", "o.json", *extra, cwd=tmp_path)
    assert_failed_cleanly(proc, tmp_path / "o.json")
    assert flag in proc.stderr


def test_failed_resume_leaves_shared_out_untouched(tmp_path):
    train(tmp_path, "c.json", 50)
    before = (tmp_path / "c.json").read_bytes()
    proc = run("train", "--fee", 999, "--days", 5, "--seed", 0, "--resume", "c.json",
               "--out", "c.json", cwd=tmp_path)
    assert_failed_cleanly(proc)
    assert (tmp_path / "c.json").read_bytes() == before


@pytest.mark.parametrize("content", [None, "", "{", "not json", '{"format": "other"}'])
@pytest.mark.parametrize("command", ["evaluate", "resume"])
def test_bad_checkpoint(tmp_path, content, command):
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content)
    if command == "evaluate":
        proc = run("evaluate", "bad.json", cwd=tmp_path)
    else:
        proc = run("train", "--fee", 200, "--days", 5, "--seed", 0, "--resume", "bad.json",
                   "--out", "o.json", cwd=tmp_path)
    assert_failed_cleanly(proc, tmp_path / "o.json")


def test_truncated_checkpoint(tmp_path):
    train(tmp_path, "c.json", 200)
    text = (tmp_path / "c.json").read_text()
    (tmp_path / "t.json").write_text(text[: len(text) // 2])
    assert_failed_cleanly(run("evaluate", "t.json", cwd=tmp_path))


def test_unknown_format_version(tmp_path):
    train(tmp_path, "c.json", 20)
    data = json.loads((tmp_path / "c.json").read_text())
    data["version"] = 99
    (tmp_path / "c.json").write_text(json.dumps(data))
    proc = run("evaluate", "c.json", cwd=tmp_path)
    assert_failed_cleanly(proc)
    assert "version" in proc.stderr


def test_out_in_missing_directory(tmp_path):
    proc = run("train", "--fee", 200, "--days", 5, "--seed", 0, "--out", "no/such/dir/o.json",
               cwd=tmp_path)
    assert_failed_cleanly(proc, tmp_path / "no/such/dir/o.json")
