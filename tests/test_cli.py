"""The program as the marker runs it: ``python -m shoplearn ...`` in a separate process."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA

ROOT = Path(__file__).resolve().parent.parent


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "shoplearn", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)


def train(tmp_path, name, *args):
    out = tmp_path / name
    result = run("train", *args, "--out", str(out))
    assert result.returncode == 0, result.stderr
    return out


def evaluate(path) -> dict:
    result = run("evaluate", str(path))
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)  # exactly one JSON object, nothing else on stdout


def reference_sha(fee, seed, days, alpha=0.5, half_life=50.0, epsilon=0.2) -> str:
    caught = {}

    def update(q, *rest):
        caught["q"] = q
        q_update(q, *rest)

    core.run_q_learning(core.ShopParams(order_fixed_cost=fee), GAMMA, days, seed,
                        epsilon_greedy, update, alpha, half_life, epsilon)
    return hashlib.sha256(np.ascontiguousarray(caught["q"], dtype="<f8").tobytes()).hexdigest()


# --- what a correct run prints ---------------------------------------------------------------


def test_train_then_evaluate_matches_run_q_learning(tmp_path):
    ckpt = train(tmp_path, "a.ckpt", "--fee", "200", "--days", "700", "--seed", "3")
    report = evaluate(ckpt)
    assert report["q_sha256"] == reference_sha(200, 3, 700)
    assert report["days_trained"] == 700
    assert (report["fee"], report["seed"]) == (200, 3)
    assert len(report["policy"]) == 11
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    optimum = core.run_value_iteration(core.ShopParams(order_fixed_cost=200), GAMMA,
                                       bellman_backup).score
    assert report["optimum"] == optimum


def test_non_default_settings_reach_the_learner(tmp_path):
    ckpt = train(tmp_path, "b.ckpt", "--fee", "50", "--days", "400", "--seed", "1",
                 "--alpha", "0.3", "--half-life", "inf", "--epsilon", "0.5")
    assert evaluate(ckpt)["q_sha256"] == reference_sha(50, 1, 400, 0.3, float("inf"), 0.5)


@pytest.mark.parametrize("a, b", [(1, 1), (100, 100), (250, 551)])
def test_resume_gives_same_table_as_one_run(tmp_path, a, b):
    whole = train(tmp_path, "whole.ckpt", "--fee", "200", "--days", str(a + b), "--seed", "9")
    part = train(tmp_path, "part.ckpt", "--fee", "200", "--days", str(a), "--seed", "9")
    # same file for --resume and --out, as the assignment allows
    train(tmp_path, "part.ckpt", "--fee", "200", "--days", str(b), "--seed", "9",
          "--resume", str(part))
    assert evaluate(part)["q_sha256"] == evaluate(whole)["q_sha256"]
    assert evaluate(part)["days_trained"] == a + b


def test_resume_does_not_replay_earlier_days(tmp_path, monkeypatch):
    """Resuming for B days runs exactly B days of the loop, not A + B."""
    from shoplearn import checkpoint, cli

    first = train(tmp_path, "r.ckpt", "--fee", "0", "--days", "5000", "--seed", "2")
    steps = []
    real_step = core.InventoryEnv.step
    monkeypatch.setattr(core.InventoryEnv, "step",
                        lambda self, a: steps.append(a) or real_step(self, a))
    assert cli.main(["train", "--fee", "0", "--days", "3", "--seed", "2",
                     "--resume", str(first), "--out", str(tmp_path / "r2.ckpt")]) == 0
    assert len(steps) == 3
    assert checkpoint.load(tmp_path / "r2.ckpt").days_trained == 5003


def test_resume_may_repeat_the_saved_settings(tmp_path):
    ckpt = train(tmp_path, "s.ckpt", "--fee", "200", "--days", "10", "--seed", "0",
                 "--half-life", "inf")
    train(tmp_path, "s2.ckpt", "--fee", "200", "--days", "10", "--seed", "0",
          "--resume", str(ckpt), "--alpha", "0.5", "--half-life", "inf", "--epsilon", "0.2")


def test_same_command_same_table(tmp_path):
    one = train(tmp_path, "1.ckpt", "--fee", "100", "--days", "300", "--seed", "4")
    two = train(tmp_path, "2.ckpt", "--fee", "100", "--days", "300", "--seed", "4")
    assert one.read_bytes() == two.read_bytes()


def test_compare_prints_one_json_object():
    result = run("compare", "--fee", "200", "--days", "500", "--n-seeds", "2")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 500, 2)
    assert [r["route"] for r in report["routes"]] == [
        "order-up-to sweep", "value iteration", "Q-learning"]
    for route in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()
    vi = report["routes"][1]
    assert vi["runs"] == 1 and abs(vi["regret_mean"]) < 1e-9


# --- what a wrong run does: message, non-zero exit, no traceback, no --out ----------------------


def assert_clean_failure(result, out: Path | None = None, words: str = ""):
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert result.stderr.strip(), "a failure must say what is wrong"
    assert words.lower() in result.stderr.lower()
    assert result.stdout == ""
    if out is not None:
        assert not out.exists()


@pytest.mark.parametrize("args, words", [
    (["--days", "5", "--seed", "0"], "--fee"),
    (["--fee", "0", "--seed", "0"], "--days"),
    (["--fee", "0", "--days", "5"], "--seed"),
    (["--fee", "-1", "--days", "5", "--seed", "0"], "--fee"),
    (["--fee", "0.5", "--days", "5", "--seed", "0"], "--fee"),
    (["--fee", "0", "--days", "0", "--seed", "0"], "--days"),
    (["--fee", "0", "--days", "5", "--seed", "-3"], "--seed"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--alpha", "0"], "--alpha"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--alpha", "1.01"], "--alpha"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--half-life", "0"], "--half-life"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--half-life", "-inf"], "--half-life"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--epsilon", "1.5"], "--epsilon"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--epsilon", "x"], "--epsilon"),
])
def test_bad_train_arguments(tmp_path, args, words):
    out = tmp_path / "never.ckpt"
    assert_clean_failure(run("train", *args, "--out", str(out)), out, words)


def test_missing_out_argument():
    assert_clean_failure(run("train", "--fee", "0", "--days", "5", "--seed", "0"), None, "--out")


@pytest.mark.parametrize("args, words", [
    (["--fee", "0", "--days", "10", "--n-seeds", "1"], "--n-seeds"),
    (["--fee", "0", "--days", "0", "--n-seeds", "2"], "--days"),
    (["--days", "10", "--n-seeds", "2"], "--fee"),
])
def test_bad_compare_arguments(args, words):
    assert_clean_failure(run("compare", *args), None, words)


@pytest.mark.parametrize("extra, words", [
    (["--fee", "100", "--seed", "0"], "fee"),
    (["--fee", "200", "--seed", "1"], "seed"),
    (["--fee", "200", "--seed", "0", "--alpha", "0.4"], "alpha"),
    (["--fee", "200", "--seed", "0", "--half-life", "inf"], "half-life"),
    (["--fee", "200", "--seed", "0", "--epsilon", "0.1"], "epsilon"),
])
def test_resume_mismatch(tmp_path, extra, words):
    ckpt = train(tmp_path, "m.ckpt", "--fee", "200", "--days", "20", "--seed", "0")
    before = ckpt.read_bytes()
    out = tmp_path / "m2.ckpt"
    result = run("train", "--days", "5", *extra, "--resume", str(ckpt), "--out", str(out))
    assert_clean_failure(result, out, words)
    assert ckpt.read_bytes() == before


def test_resume_mismatch_does_not_touch_out_when_it_is_the_same_file(tmp_path):
    ckpt = train(tmp_path, "same.ckpt", "--fee", "200", "--days", "20", "--seed", "0")
    before = ckpt.read_bytes()
    result = run("train", "--fee", "1", "--days", "5", "--seed", "0",
                 "--resume", str(ckpt), "--out", str(ckpt))
    assert_clean_failure(result, None, "fee")
    assert ckpt.read_bytes() == before


def damaged_files(tmp_path):
    good = train(tmp_path, "good.ckpt", "--fee", "0", "--days", "50", "--seed", "0")
    text = good.read_text()
    files = {}
    for name, content in [
        ("truncated", text[: len(text) // 2]),
        ("one_byte_short", text[:-1]),
        ("empty", ""),
        ("garbage", "\x00\x01 not json"),
        ("version", text.replace('"version": 1', '"version": 2')),
        ("edited", text.replace('"days_trained": 50', '"days_trained": 49')),
    ]:
        path = tmp_path / f"{name}.ckpt"
        path.write_text(content)
        files[name] = path
    files["missing"] = tmp_path / "missing.ckpt"
    return files


@pytest.mark.parametrize("kind", ["truncated", "one_byte_short", "empty", "garbage", "version",
                                  "edited", "missing"])
def test_bad_checkpoint_for_evaluate_and_resume(tmp_path, kind):
    path = damaged_files(tmp_path)[kind]
    assert_clean_failure(run("evaluate", str(path)))
    out = tmp_path / "out.ckpt"
    assert_clean_failure(run("train", "--fee", "0", "--days", "5", "--seed", "0",
                             "--resume", str(path), "--out", str(out)), out)


def test_known_table_does_not_change(tmp_path):
    """Regression guard: this hash was printed by the program for this command on the first
    working version. Any change in the learners, the loop or the numpy pin that alters the table
    fails here, on every operating system CI runs on."""
    ckpt = train(tmp_path, "known.ckpt", "--fee", "200", "--days", "3000", "--seed", "0")
    assert evaluate(ckpt)["q_sha256"] == (
        "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180")
