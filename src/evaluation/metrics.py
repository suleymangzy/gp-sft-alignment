"""Evaluation metrics: response length, token-level KL, VRAM and wall time.

Everything here is independent of any specific trainer so that notebooks can
re-use it for every model (SFT, GRPO, DPO, R-DPO).
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class ResourceTracker:
    """Accumulating wall-clock / peak-VRAM tracker that survives resumes.

    Args:
        initial_seconds: Time already spent in earlier (interrupted) sessions.
        initial_peak_gb: Peak VRAM (GB) already observed in earlier sessions.

    Use as a context manager or via :meth:`start` / :meth:`stop`.
    """

    def __init__(
        self, initial_seconds: float = 0.0, initial_peak_gb: float = 0.0
    ) -> None:
        """Create a tracker with carried-over totals."""
        self.seconds = float(initial_seconds)
        self.peak_vram_gb = float(initial_peak_gb)
        self._t0: float | None = None

    @staticmethod
    def _cuda() -> Any | None:
        try:
            import torch
        except ImportError:  # pragma: no cover
            return None
        return torch if torch.cuda.is_available() else None

    def start(self) -> ResourceTracker:
        """Reset the CUDA peak counter and start the clock."""
        torch = self._cuda()
        if torch is not None:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._t0 = time.perf_counter()
        return self

    def stop(self) -> ResourceTracker:
        """Stop the clock and fold the interval into the totals."""
        self.update()
        self._t0 = None
        return self

    def update(self) -> ResourceTracker:
        """Fold the running interval into totals without stopping."""
        torch = self._cuda()
        if torch is not None:
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1024**3
            self.peak_vram_gb = max(self.peak_vram_gb, peak)
        if self._t0 is not None:
            now = time.perf_counter()
            self.seconds += now - self._t0
            self._t0 = now
        return self

    def __enter__(self) -> ResourceTracker:
        """Start tracking."""
        return self.start()

    def __exit__(self, *exc: object) -> None:
        """Stop tracking."""
        self.stop()

    def report(self) -> dict[str, float]:
        """``{"seconds", "minutes", "peak_vram_gb"}`` totals."""
        return {
            "seconds": round(self.seconds, 2),
            "minutes": round(self.seconds / 60.0, 3),
            "peak_vram_gb": round(self.peak_vram_gb, 3),
        }


def response_token_lengths(texts: Sequence[str], tokenizer: Any) -> list[int]:
    """Token count of every response (no special tokens)."""
    return [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]


def mean_response_length(lengths: Sequence[float]) -> dict[str, float]:
    """Mean/median/std of response lengths (verbosity-bias indicator)."""
    arr = np.asarray(lengths, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan")}
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
    }


def token_level_kl(
    logits_p: Any, logits_q: Any, mask: Any, chunk_size: int = 16
) -> dict[str, Any]:
    """Exact per-token ``KL(p || q)`` over the full vocabulary.

    Args:
        logits_p: ``(B, T, V)`` logits of the evaluated policy.
        logits_q: ``(B, T, V)`` logits of the reference (SFT) model.
        mask: ``(B, T)`` 1 for response tokens that count.
        chunk_size: Maximum number of token positions processed at once.

    Returns:
        ``{"kl_sum", "n_tokens", "kl_mean", "per_token"}`` where ``per_token``
        is the ``(B, T)`` KL tensor (zero outside ``mask``).
    """
    import torch

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if logits_p.shape != logits_q.shape or logits_p.shape[:-1] != mask.shape:
        raise ValueError("logits and mask shapes do not match")
    per_token = torch.zeros(mask.shape, dtype=torch.float32, device=logits_p.device)
    m = mask.to(device=logits_p.device, dtype=per_token.dtype)
    for row in range(logits_p.shape[0]):
        for start in range(0, logits_p.shape[1], chunk_size):
            end = min(start + chunk_size, logits_p.shape[1])
            logp = torch.log_softmax(logits_p[row, start:end].float(), dim=-1)
            logq = torch.log_softmax(logits_q[row, start:end].float(), dim=-1)
            per_token[row, start:end] = (
                (logp.exp() * (logp - logq)).sum(dim=-1) * m[row, start:end]
            )
    n = m.sum()
    return {
        "kl_sum": float(per_token.sum()),
        "n_tokens": int(n),
        "kl_mean": float(per_token.sum() / n.clamp(min=1)),
        "per_token": per_token,
    }


def load_run_summaries(root: str | Path, filename: str = "summary.json") -> pd.DataFrame:
    """Collect ``<root>/<run>/summary.json`` files into one table."""
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(root).glob(f"*/{filename}")):
        with path.open(encoding="utf-8") as handle:
            rows.append(json.load(handle))
    return pd.DataFrame(rows)


def history_frame(history: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Training history (list of dict rows) as a DataFrame."""
    return pd.DataFrame(list(history))
