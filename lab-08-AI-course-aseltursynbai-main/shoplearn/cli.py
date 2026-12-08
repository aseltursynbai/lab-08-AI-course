"""Command line: ``python -m shoplearn {train, evaluate, compare}``.

Every failure the user can cause ends in ``fail``: a one-line message on standard error, exit
code 1 (2 for a malformed command line, as argparse does), no traceback and no ``--out`` written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from typing import Any, NoReturn

import numpy as np

from shoplearn import GAMMA, checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.lab08_core import (compare_strategies, greedy_policy, run_value_iteration,
                                  score_policy)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import Settings, Trainer, check_settings

DEFAULTS = {"alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}


class UsageError(Exception):
    """Something the user asked for that the program refuses."""


# ---- argument types: each rejects a value outside the range the assignment allows ----------


def _int_at_least(low: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be >= {low}, got {value}")
        return value
    return parse


def _float_in(name: str, ok, allowed: str):
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
        if math.isnan(value) or not ok(value):
            raise argparse.ArgumentTypeError(f"{name} must be {allowed}, got {text}")
        return value
    return parse


alpha_type = _float_in("alpha", lambda x: 0.0 < x <= 1.0, "in (0, 1]")
half_life_type = _float_in("half-life", lambda x: x > 0.0, "> 0 (inf allowed)")
epsilon_type = _float_in("epsilon", lambda x: 0.0 <= x <= 1.0, "in [0, 1]")


class _Parser(argparse.ArgumentParser):
    """argparse, but with a one-line error instead of the full usage block."""

    def error(self, message: str) -> NoReturn:
        self.exit(2, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="python -m shoplearn",
                     description="Q-learning for the Lab 07 shop that remembers between runs.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    t = sub.add_parser("train", help="train (or continue training) and write a checkpoint")
    t.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, >= 0")
    t.add_argument("--days", type=_int_at_least(1), required=True, help="days in this run, >= 1")
    t.add_argument("--seed", type=_int_at_least(0), required=True, help="seed, >= 0")
    t.add_argument("--out", required=True, help="checkpoint file to write")
    t.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    t.add_argument("--alpha", type=alpha_type, help="first step size, (0, 1], default 0.5")
    t.add_argument("--half-life", type=half_life_type, help="step-size half-life, default 50")
    t.add_argument("--epsilon", type=epsilon_type, help="exploration, [0, 1], default 0.2")

    e = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint (JSON)")
    e.add_argument("file", help="checkpoint file")

    c = sub.add_parser("compare", help="run the three routes of Lab 07 (JSON)")
    c.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, >= 0")
    c.add_argument("--days", type=_int_at_least(1), required=True, help="Q-learning days, >= 1")
    c.add_argument("--n-seeds", type=_int_at_least(2), required=True, help="seeds 0..K-1, K >= 2")
    return parser


# ---- commands ------------------------------------------------------------------------------


def cmd_train(args: argparse.Namespace) -> None:
    given = {"alpha": args.alpha, "half_life": args.half_life, "epsilon": args.epsilon}
    if args.resume is None:
        settings = Settings(fee=args.fee, seed=args.seed,
                            **{k: DEFAULTS[k] if v is None else v for k, v in given.items()})
        check_settings(settings)
        trainer = Trainer.fresh(settings)
    else:
        trainer = checkpoint.load(args.resume)
        saved = trainer.settings
        wanted = {"fee": args.fee, "seed": args.seed, **given}
        clashes = [f"--{k.replace('_', '-')} {v} but the checkpoint has {getattr(saved, k)}"
                   for k, v in wanted.items() if v is not None and v != getattr(saved, k)]
        if clashes:
            raise UsageError("resume does not match the checkpoint: " + "; ".join(clashes))
    trainer.train(args.days)
    checkpoint.save(trainer, args.out)


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint ``evaluate`` reports, exactly as the assignment defines it."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(trainer: Trainer) -> dict[str, Any]:
    params = trainer.settings.params()
    policy = greedy_policy(trainer.q, trainer.mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": trainer.days_trained,
        "fee": trainer.settings.fee,
        "seed": trainer.settings.seed,
        "alpha": trainer.settings.alpha,
        "half_life": checkpoint._float_out(trainer.settings.half_life),
        "epsilon": trainer.settings.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(trainer.q),
    }


def cmd_evaluate(args: argparse.Namespace) -> None:
    print(json.dumps(evaluate(checkpoint.load(args.file))))


def cmd_compare(args: argparse.Namespace) -> None:
    params = Settings(fee=args.fee, seed=0).params()
    result = compare_strategies(params, GAMMA, backup=bellman_backup,
                                choose_action=epsilon_greedy, update=q_update,
                                q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    # Wall-clock time is dropped so that the same command prints the same text every time.
    routes = [{k: v for k, v in row.items() if k != "seconds_per_run"} for row in result.rows()]
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": result.optimum, "routes": routes}))


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def fail(message: str, code: int = 1) -> NoReturn:
    print(f"shoplearn: error: {message}", file=sys.stderr)
    raise SystemExit(code)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        COMMANDS[args.command](args)
    except (CheckpointError, UsageError, ValueError) as exc:
        fail(str(exc))
    except OSError as exc:
        fail(f"{exc.strerror or exc}: {exc.filename or ''}".rstrip(": "))
    except KeyboardInterrupt:
        fail("interrupted; nothing was written", 130)
    except Exception as exc:  # last resort: still no traceback for the user
        fail(f"unexpected {type(exc).__name__}: {exc}")
    return 0
