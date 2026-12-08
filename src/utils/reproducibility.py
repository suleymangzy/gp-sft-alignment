"""Deterministic seeding helpers."""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = False) -> int:
    """Seed Python, NumPy and (if installed) PyTorch.

    Args:
        seed: Seed value.
        deterministic: Also force deterministic cuDNN/CUDA behavior (slower).

    Returns:
        The seed that was set.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def derive_seed(base_seed: int, *keys: int | str) -> int:
    """Derive a stable sub-seed, e.g. per GP generation or individual.

    Integer keys must be non-negative.
    """
    entropy = [base_seed, *(_to_int(key) for key in keys)]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def _to_int(key: int | str) -> int:
    """Map a key to a non-negative integer deterministically."""
    if isinstance(key, int):
        return key
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
