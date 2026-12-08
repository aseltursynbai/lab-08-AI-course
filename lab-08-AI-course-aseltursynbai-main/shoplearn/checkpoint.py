"""Reading and writing a ``Trainer`` as a JSON checkpoint.

Layout (format version 1)::

    {"format": "shoplearn-checkpoint", "version": 1,
     "body": {"settings": {...}, "days_trained": n, "q": [[...]], "visits": [[...]],
              "env": <InventoryEnv.get_state()>, "agent_rng": <bit_generator.state>},
     "sha256": <hash of the body>}

Python's ``json`` writes a float as the shortest text that reads back to the same float, so the
table survives the round trip bit for bit. ``-inf`` (orders that do not fit) is not valid JSON;
it is written as ``null`` and restored from the legality mask. The hash catches a file that was
cut short or edited by hand.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from shoplearn.lab08_core import InventoryEnv, legal_mask
from shoplearn.training import Settings, Trainer, check_settings

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be used: missing, damaged, or of an unknown format."""


def _body_hash(body: dict[str, Any]) -> str:
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _float_out(x: float) -> float | str:
    return "inf" if math.isinf(x) else x


def _float_in(x: Any) -> float:
    if x == "inf":
        return math.inf
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"expected a number, got {x!r}")
    return float(x)


def _int_in(x: Any) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"expected an integer, got {x!r}")
    return x


def to_dict(trainer: Trainer) -> dict[str, Any]:
    """The checkpoint as a JSON-ready dict."""
    s = trainer.settings
    body = {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": _float_out(s.half_life), "epsilon": s.epsilon},
        "days_trained": trainer.days_trained,
        "q": [[float(x) if ok else None for x, ok in zip(row, mrow)]
              for row, mrow in zip(trainer.q.tolist(), trainer.mask.tolist())],
        "visits": [[int(v) for v in row] for row in trainer.visits.tolist()],
        "env": trainer.env.get_state(),
        "agent_rng": trainer.agent_rng.bit_generator.state,
    }
    return {"format": FORMAT, "version": VERSION, "body": body, "sha256": _body_hash(body)}


def from_dict(data: Any) -> Trainer:
    """Rebuild a ``Trainer``; ``CheckpointError`` says what is wrong otherwise."""
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise CheckpointError("not a shoplearn checkpoint")
    if data.get("version") != VERSION:
        raise CheckpointError(f"checkpoint format version {data.get('version')!r} is not "
                              f"supported (this program reads version {VERSION})")
    body = data.get("body")
    if not isinstance(body, dict) or data.get("sha256") != _body_hash(body):
        raise CheckpointError("checkpoint is damaged (its checksum does not match)")
    try:
        raw = body["settings"]
        settings = Settings(fee=_int_in(raw["fee"]), seed=_int_in(raw["seed"]),
                            alpha=_float_in(raw["alpha"]),
                            half_life=_float_in(raw["half_life"]),
                            epsilon=_float_in(raw["epsilon"]))
        check_settings(settings)
        params = settings.params()
        mask = legal_mask(params)

        q = np.full(mask.shape, -np.inf)
        visits = np.zeros(mask.shape)
        q_rows, v_rows = body["q"], body["visits"]
        if len(q_rows) != mask.shape[0] or len(v_rows) != mask.shape[0]:
            raise ValueError("q and visits must have one row per stock level")
        for s in range(mask.shape[0]):
            if len(q_rows[s]) != mask.shape[1] or len(v_rows[s]) != mask.shape[1]:
                raise ValueError("q and visits must have one column per order size")
            for a in range(mask.shape[1]):
                cell, count = q_rows[s][a], _int_in(v_rows[s][a])
                if count < 0:
                    raise ValueError("visit counts must not be negative")
                visits[s, a] = count
                if mask[s, a]:
                    q[s, a] = _float_in(cell)
                    if not math.isfinite(q[s, a]):
                        raise ValueError("q must be finite on orders that fit")
                elif cell is not None:
                    raise ValueError(f"q[{s}][{a}] is an order that does not fit; expected null")

        days = _int_in(body["days_trained"])
        if days < 0:
            raise ValueError("days_trained must not be negative")

        env = InventoryEnv(params)
        env.set_state(body["env"])
        if env.get_state()["stock"] is None or env.get_state()["rng"] is None:
            raise ValueError("the shop was never reset")
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = body["agent_rng"]
    except CheckpointError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, IndexError) as exc:
        raise CheckpointError(f"checkpoint is damaged: {exc}") from exc
    return Trainer(settings, env, agent_rng, q, visits, days)


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def save(trainer: Trainer, path: str | os.PathLike[str]) -> None:
    """Write atomically: a crash mid-write leaves any older file at ``path`` intact."""
    path = Path(path)
    text = json.dumps(to_dict(trainer), allow_nan=False)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o666 & ~_umask())  # mkstemp makes 0600; give the usual permissions
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path: str | os.PathLike[str]) -> Trainer:
    """Read a checkpoint; ``CheckpointError`` if it is missing, damaged or unknown."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise CheckpointError(f"checkpoint {path} does not exist") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"checkpoint {path} is damaged or truncated (not valid JSON)") from exc
    return from_dict(data)
