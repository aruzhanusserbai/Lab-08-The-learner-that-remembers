"""The command line: ``python -m shoplearn train | evaluate | compare``.

Every error a user can cause ends the same way: a one-line message on standard error, a
non-zero exit code, no traceback, and no ``--out`` file written. Wrong or missing arguments are
caught by ``argparse`` (exit code 2); a bad checkpoint or a resume that does not match it exits
with code 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, GAMMA,
                                Session, Settings, new_session, train)


class UsageError(Exception):
    """The arguments are valid one by one but do not fit together (e.g. a resume mismatch)."""


# --- argument types: each turns the text into a value or explains why it cannot ------------


def _integer(minimum: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}, got {value}")
        return value
    return parse


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _number(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text: str) -> float:
    value = _number(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def _epsilon(text: str) -> float:
    value = _number(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """The parser for all three commands."""
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Q-learning for the Lab 08 shop, with checkpoints that resume bit for bit.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    tr = commands.add_parser("train", help="train (or continue training) and save a checkpoint")
    tr.add_argument("--fee", type=_integer(0), required=True, help="delivery fee, integer >= 0")
    tr.add_argument("--days", type=_integer(1), required=True, help="days to train in this run")
    tr.add_argument("--seed", type=_integer(0), required=True, help="seed of the run, >= 0")
    tr.add_argument("--out", required=True, help="checkpoint file to write")
    tr.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    tr.add_argument("--alpha", type=_alpha,
                    help=f"first step size in (0, 1] (default {DEFAULT_ALPHA})")
    tr.add_argument("--half-life", type=_half_life,
                    help=f"step-size half-life in visits, > 0 or inf (default {DEFAULT_HALF_LIFE:g})")
    tr.add_argument("--epsilon", type=_epsilon,
                    help=f"exploration probability in [0, 1] (default {DEFAULT_EPSILON})")
    tr.set_defaults(handler=cmd_train)

    ev = commands.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    ev.add_argument("file", metavar="FILE", help="checkpoint to evaluate")
    ev.set_defaults(handler=cmd_evaluate)

    cp = commands.add_parser("compare", help="run the three routes of Lab 07 side by side")
    cp.add_argument("--fee", type=_integer(0), required=True, help="delivery fee, integer >= 0")
    cp.add_argument("--days", type=_integer(1), required=True, help="days for Q-learning")
    cp.add_argument("--n-seeds", type=_integer(2), required=True, help="seeds 0..K-1, K >= 2")
    cp.set_defaults(handler=cmd_compare)
    return parser


# --- commands --------------------------------------------------------------------------------


def cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    """Start or continue training, then write the checkpoint."""
    if args.resume is None:
        settings = Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon)
        session = new_session(settings)
    else:
        session = checkpoint.load(args.resume)
        _check_resume_matches(session, args)
    train(session, args.days)
    checkpoint.save(session, args.out)
    return {"out": args.out, "days_trained": session.days_trained, "q_sha256": q_sha256(session.q)}


def _check_resume_matches(session: Session, args: argparse.Namespace) -> None:
    saved = session.settings
    given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
             "half-life": args.half_life, "epsilon": args.epsilon}
    stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
              "half-life": saved.half_life, "epsilon": saved.epsilon}
    wrong = [f"--{name} {given[name]:g} but the checkpoint has {stored[name]:g}"
             for name in given if given[name] is not None and given[name] != stored[name]]
    if wrong:
        raise UsageError(f"resume does not match {args.resume}: " + "; ".join(wrong))


def cmd_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Score the greedy policy of the saved table against the optimum."""
    session = checkpoint.load(args.file)
    params, mask = session.settings.params, session.mask
    policy = core.greedy_policy(session.q, mask)
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    s = session.settings
    return {
        "days_trained": session.days_trained,
        "fee": s.fee,
        "seed": s.seed,
        "alpha": s.alpha,
        "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
        "epsilon": s.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "policy_description": core.describe_policy(policy),
        "q_sha256": q_sha256(session.q),
    }


def cmd_compare(args: argparse.Namespace) -> dict[str, Any]:
    """The three routes of Lab 07 on the shop with this fee."""
    params = core.ShopParams(order_fixed_cost=args.fee)
    comparison = core.compare_strategies(
        params, GAMMA, backup=bellman_backup, choose_action=epsilon_greedy, update=q_update,
        q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    return {
        "fee": args.fee,
        "days": args.days,
        "n_seeds": args.n_seeds,
        "optimum": comparison.optimum,
        "routes": [{"route": row["route"], "runs": row["runs"],
                    "regret_mean": row["regret_mean"], "score_sd": row["score_sd"]}
                   for row in comparison.rows()],
    }


def q_sha256(q: np.ndarray) -> str:
    """Fingerprint of the table, as the assignment defines it."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)  # exits with code 2 and a message on a bad argument
    try:
        result = args.handler(args)
    except (CheckpointError, UsageError) as exc:
        print(f"{parser.prog} {args.command}: error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0
