"""Writing a training session to a file and reading it back.

The file is JSON:

    {"format": "shoplearn-checkpoint", "version": 1,
     "sha256": "<hash of the payload>", "payload": {...}}

``payload`` holds the settings, the day count, the table, the visit counts, the shop
(``InventoryEnv.get_state``) and the state of the agent's generator. Floats are written with
Python's ``repr``, which reads back to the same bits. JSON has no infinity, so ``-inf`` in the
table is written as ``null`` and an infinite half-life as the string ``"inf"``.

The checksum catches a file that was cut short or edited by hand; the version lets a later
program refuse a file it does not understand instead of misreading it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn.training import Session, Settings, settings_problems

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that is missing, damaged or of a version this program does not read."""


def save(session: Session, path: str | Path) -> None:
    """Write ``session`` to ``path``, replacing the file only once the new one is complete."""
    payload = _payload(session)
    document = {"format": FORMAT, "version": VERSION, "sha256": _digest(payload),
                "payload": payload}
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(document, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)  # atomic: a crash leaves the old file or the new one, never half
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise CheckpointError(f"cannot write checkpoint {path}: {exc.strerror or exc}") from exc


def load(path: str | Path) -> Session:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: If the file is missing, unreadable, not a checkpoint, of another
            version, does not match its checksum, or holds values that cannot be a session.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint {path} does not exist") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint {path} is damaged (not valid JSON; truncated?)") from None
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    if document.get("version") != VERSION:
        raise CheckpointError(f"checkpoint {path} has format version {document.get('version')!r}; "
                              f"this program reads version {VERSION} only")
    payload = document.get("payload")
    if document.get("sha256") != _digest(payload):
        raise CheckpointError(f"checkpoint {path} is damaged (checksum does not match)")
    try:
        return _session(payload)
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError) as exc:
        raise CheckpointError(f"checkpoint {path} is damaged ({exc})") from None


def _digest(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _payload(session: Session) -> dict[str, Any]:
    s = session.settings
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
                     "epsilon": s.epsilon},
        "days_trained": session.days_trained,
        "q": [[None if math.isinf(x) else x for x in row] for row in session.q.tolist()],
        "visits": [[int(x) for x in row] for row in session.visits.tolist()],
        "env": session.env.get_state(),
        "agent_rng": session.agent_rng.bit_generator.state,
    }


def _session(payload: dict[str, Any]) -> Session:
    raw = payload["settings"]
    half_life = math.inf if raw["half_life"] == "inf" else raw["half_life"]
    problems = settings_problems(raw["fee"], raw["seed"], raw["alpha"], half_life, raw["epsilon"])
    if problems:
        raise ValueError("; ".join(problems))
    settings = Settings(raw["fee"], raw["seed"], raw["alpha"], half_life, raw["epsilon"])
    mask = legal_mask(settings.params)

    days = payload["days_trained"]
    if not isinstance(days, int) or isinstance(days, bool) or days < 0:
        raise ValueError(f"days_trained must be an integer >= 0, got {days!r}")

    rows = payload["q"]
    if len(rows) != mask.shape[0] or any(len(row) != mask.shape[1] for row in rows):
        raise ValueError(f"q must be {mask.shape[0]} x {mask.shape[1]}")
    q = np.full(mask.shape, -np.inf)
    for (stock, order), legal in np.ndenumerate(mask):
        value = rows[stock][order]
        if legal:
            if not isinstance(value, (int, float)) or isinstance(value, bool) \
                    or not math.isfinite(value):
                raise ValueError(f"q[{stock}][{order}] must be a finite number")
            q[stock, order] = float(value)
        elif value is not None:
            raise ValueError(f"q[{stock}][{order}] is an order that does not fit; must be null")

    visits = np.array(payload["visits"], dtype=float)
    if visits.shape != mask.shape or (visits < 0).any() or (visits[~mask] != 0).any():
        raise ValueError("visits must be non-negative counts on legal orders")
    if visits.sum() != days:
        raise ValueError(f"visits add up to {visits.sum():g} days, but days_trained is {days}")

    env = InventoryEnv(settings.params)
    env.set_state(payload["env"])  # raises ValueError on nonsense
    if env.get_state()["stock"] is None:
        raise ValueError("the saved shop was never reset")

    agent_rng = np.random.default_rng(0)
    try:
        agent_rng.bit_generator.state = payload["agent_rng"]
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"agent generator state: {exc}") from None
    return Session(settings, days, q, visits, env, agent_rng)

