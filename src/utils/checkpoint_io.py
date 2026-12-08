"""GP generation checkpoints (``--resume``) and a SHA-256 + Jaccard fitness cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_CHECKPOINT_RE = re.compile(r"^gen_(\d+)\.json$")


def add_resume_argument(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the ``--resume`` flag used by the GP evolution entry point."""
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest generation checkpoint if one exists.",
    )
    return parser


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON via a temp file so an interrupted run never leaves a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    os.replace(tmp, path)


def atomic_write_json(path: str | Path, payload: Any) -> None:
    """Public atomic JSON writer (see :func:`_atomic_write_json`)."""
    _atomic_write_json(Path(path), payload)


def capture_rng_state() -> dict[str, Any]:
    """Snapshot Python and NumPy RNG states in a JSON-serializable form."""
    version, internal, gauss = random.getstate()
    numpy_state = np.random.get_state()
    return {
        "python": [version, list(internal), gauss],
        "numpy": [
            numpy_state[0],
            numpy_state[1].tolist(),
            int(numpy_state[2]),
            int(numpy_state[3]),
            float(numpy_state[4]),
        ],
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG states captured by :func:`capture_rng_state`."""
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state(
        (name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached)
    )


def checkpoint_path(checkpoint_dir: str | Path, generation: int) -> Path:
    """Path of the checkpoint file for a generation."""
    return Path(checkpoint_dir) / f"gen_{generation:04d}.json"


def save_checkpoint(
    checkpoint_dir: str | Path, generation: int, state: dict[str, Any]
) -> Path:
    """Save a JSON-serializable GP state (population, fitness, RNG, ...).

    The RNG state is added automatically under ``"rng_state"`` if absent.
    """
    payload = {"generation": generation, "rng_state": capture_rng_state(), **state}
    path = checkpoint_path(checkpoint_dir, generation)
    _atomic_write_json(path, payload)
    return path


def find_latest_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    """Return the highest-generation checkpoint file, or None."""
    directory = Path(checkpoint_dir)
    if not directory.is_dir():
        return None
    found = [
        (int(match.group(1)), path)
        for path in directory.iterdir()
        if (match := _CHECKPOINT_RE.match(path.name))
    ]
    return max(found, key=lambda item: item[0])[1] if found else None


def load_checkpoint(
    checkpoint_dir: str | Path,
    generation: int | None = None,
    restore_rng: bool = True,
) -> dict[str, Any] | None:
    """Load a checkpoint (latest by default); return None if none exists."""
    path = (
        checkpoint_path(checkpoint_dir, generation)
        if generation is not None
        else find_latest_checkpoint(checkpoint_dir)
    )
    if path is None or not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        state: dict[str, Any] = json.load(handle)
    if restore_rng and "rng_state" in state:
        restore_rng_state(state["rng_state"])
    return state


def sha256_of_ids(ids: Iterable[int | str]) -> str:
    """Order-independent SHA-256 of a set of sample ids."""
    joined = "\n".join(sorted({str(i) for i in ids}))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def jaccard(a: frozenset[Any], b: frozenset[Any]) -> float:
    """Jaccard similarity of two sets (1.0 for two empty sets)."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class CacheHit:
    """Result of a cache lookup."""

    key: str
    fitness: dict[str, float]
    similarity: float
    exact: bool


class FitnessCache:
    """Cache proxy-evaluation fitness keyed by the selected-sample set.

    An identical selection (same SHA-256) is an exact hit; otherwise the most
    similar cached selection is reused if its Jaccard similarity is at least
    ``threshold`` (``gp.jaccard_cache_threshold``), skipping a costly micro-SFT.
    """

    def __init__(self, threshold: float = 0.95) -> None:
        """Create an empty cache."""
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self._entries: dict[str, tuple[frozenset[str], dict[str, float]]] = {}

    def __len__(self) -> int:
        """Number of cached selections."""
        return len(self._entries)

    def lookup(self, ids: Iterable[int | str]) -> CacheHit | None:
        """Return an exact or near-duplicate hit, or None."""
        selection = frozenset(str(i) for i in ids)
        key = sha256_of_ids(selection)
        if key in self._entries:
            return CacheHit(key, self._entries[key][1], 1.0, True)

        best: CacheHit | None = None
        for other_key, (other, fitness) in self._entries.items():
            similarity = jaccard(selection, other)
            if similarity >= self.threshold and (
                best is None or similarity > best.similarity
            ):
                best = CacheHit(other_key, fitness, similarity, False)
        return best

    def store(self, ids: Iterable[int | str], fitness: dict[str, float]) -> str:
        """Cache ``fitness`` for a selection and return its SHA-256 key."""
        selection = frozenset(str(i) for i in ids)
        key = sha256_of_ids(selection)
        self._entries[key] = (selection, dict(fitness))
        return key

    def save(self, path: str | Path) -> None:
        """Persist the cache as JSON."""
        payload = {
            "threshold": self.threshold,
            "entries": {
                key: {"ids": sorted(ids), "fitness": fitness}
                for key, (ids, fitness) in self._entries.items()
            },
        }
        _atomic_write_json(Path(path), payload)

    @classmethod
    def load(cls, path: str | Path, threshold: float | None = None) -> FitnessCache:
        """Load a cache saved by :meth:`save` (missing file -> empty cache)."""
        file = Path(path)
        if not file.exists():
            return cls(threshold if threshold is not None else 0.95)
        with file.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        cache = cls(threshold if threshold is not None else payload["threshold"])
        for key, entry in payload["entries"].items():
            cache._entries[key] = (frozenset(entry["ids"]), entry["fitness"])
        return cache
