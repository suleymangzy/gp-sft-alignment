"""Six data-quality features computed with ``Qwen/Qwen2.5-0.5B``.

Features (in :data:`FEATURE_NAMES` order):

* ``L_x``  - prompt length in tokens.
* ``L_y``  - response length in tokens.
* ``PPL``  - conditional perplexity ``exp(CE(y|x))``.
* ``IFD``  - Instruction-Following Difficulty ``CE(y|x) / CE(y)``.
* ``H_y``  - mean token-level predictive entropy of the model over the
  response positions (conditioned on ``x``).
* ``D_div`` - ``TTR * d_cos``: response type-token ratio times the cosine
  distance to the sample's K-Means centroid.

The conditional pass over ``[x; y]`` yields ``L_x``, ``L_y``, ``PPL`` and
``H_y``; ``IFD`` additionally needs the unconditional ``CE(y)``, which is an
extra forward pass over ``y`` alone (preceded by a single separator token so
every response token is scored).

After extraction, each feature is clipped to its percentile range
(``preprocessing.clip_percentiles``) and min-max normalized to ``[0, 1]``.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.utils.config_loader import ConfigLoader

if TYPE_CHECKING:
    import torch

FEATURE_NAMES: tuple[str, ...] = ("L_x", "L_y", "PPL", "IFD", "H_y", "D_div")
PROMPT_HEADER = "### Instruction:\n"
PROMPT_FOOTER = "\n\n### Response:\n"
_EPS = 1e-8


def response_token_stats(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token cross-entropy and predictive entropy.

    Args:
        logits: ``(T, V)`` logits at the positions predicting ``targets``.
        targets: ``(T,)`` target token ids.

    Returns:
        ``(ce, entropy)``, each of shape ``(T,)`` in float32.
    """
    import torch

    log_probs = torch.log_softmax(logits.float(), dim=-1)
    ce = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
    return ce, entropy


def type_token_ratio(token_ids: Sequence[int]) -> float:
    """Unique tokens divided by total tokens (0.0 for an empty sequence)."""
    return len(set(token_ids)) / len(token_ids) if len(token_ids) else 0.0


class FeatureExtractor:
    """Compute raw ``L_x, L_y, PPL, IFD, H_y`` and ``TTR`` with a causal LM."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        device: str | None = None,
        batch_size: int = 8,
        max_prompt_tokens: int = 512,
        max_response_tokens: int = 512,
    ) -> None:
        """Load the model and tokenizer.

        Args:
            model_name: Hugging Face causal LM id.
            device: ``"cuda"``/``"cpu"``; auto-detected if None.
            batch_size: Sequences per forward pass.
            max_prompt_tokens: Prompt tokens kept for scoring.
            max_response_tokens: Response tokens kept for scoring.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
            .to(self.device)
            .eval()
        )
        eos = self.tokenizer.eos_token_id
        if eos is None:
            raise ValueError(f"{model_name} tokenizer has no EOS token for separation")
        self.sep_id: int = eos
        self.pad_id: int = self.tokenizer.pad_token_id or eos
        self.batch_size = batch_size
        self.max_prompt_tokens = max_prompt_tokens
        self.max_response_tokens = max_response_tokens
        self._header = self._tokenize(PROMPT_HEADER)
        self._footer = self._tokenize(PROMPT_FOOTER)

    def _tokenize(self, text: str) -> list[int]:
        """Tokenize without special tokens."""
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _padded_logits(self, sequences: list[list[int]]) -> torch.Tensor:
        """Right-pad ``sequences`` and return logits of shape ``(B, T, V)``."""
        import torch

        width = max(len(s) for s in sequences)
        ids = torch.full((len(sequences), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(sequences), width), dtype=torch.long)
        for row, seq in enumerate(sequences):
            ids[row, : len(seq)] = torch.tensor(seq)
            mask[row, : len(seq)] = 1
        with torch.no_grad():
            return self.model(
                input_ids=ids.to(self.device), attention_mask=mask.to(self.device)
            ).logits

    def extract(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
        show_progress: bool = True,
        checkpoint: Path | None = None,
        save_every: int = 100,
    ) -> pd.DataFrame:
        """Extract raw features for each ``(prompt, response)`` pair.

        With ``checkpoint`` the partial result is written every ``save_every``
        batches and reused on restart (only when the inputs are unchanged).

        Returns:
            DataFrame with columns ``L_x, L_y, PPL, IFD, H_y, TTR`` aligned with
            the inputs. ``L_x``/``L_y`` are untruncated token counts; the loss
            statistics use at most ``max_prompt_tokens``/``max_response_tokens``.
        """
        import torch
        from tqdm.auto import tqdm

        if len(prompts) != len(responses):
            raise ValueError("prompts and responses must have the same length")
        bodies = [self._tokenize(p) for p in prompts]
        targets = [self._tokenize(r) for r in responses]
        context = [
            self._header + body[: self.max_prompt_tokens] + self._footer
            for body in bodies
        ]
        trimmed = [t[: self.max_response_tokens] for t in targets]

        out = np.zeros((len(prompts), 6), dtype=np.float64)
        done = np.zeros(len(prompts), dtype=bool)
        fingerprint = np.array(
            [len(prompts), sum(map(len, context)), sum(map(len, trimmed))], dtype=np.int64
        )
        if checkpoint is not None and Path(checkpoint).exists():
            with np.load(checkpoint) as saved:
                matches = np.array_equal(saved["fingerprint"], fingerprint)
                if matches:
                    out, done = saved["out"].copy(), saved["done"].copy()
            if matches:
                print(f"Checkpoint yüklendi: {int(done.sum())}/{len(done)} örnek hazır")

        def flush() -> None:
            if checkpoint is None:
                return
            tmp = Path(str(checkpoint) + ".tmp.npz")
            np.savez(tmp, out=out, done=done, fingerprint=fingerprint)
            tmp.replace(checkpoint)

        order = sorted(
            range(len(prompts)),
            key=lambda i: len(context[i]) + len(trimmed[i]),
            reverse=True,
        )
        batches = range(0, len(order), self.batch_size)
        for step, start in enumerate(
            tqdm(batches, disable=not show_progress, desc="features"), start=1
        ):
            idx = order[start : start + self.batch_size]
            if done[idx].all():
                continue
            cond_logits = self._padded_logits([context[i] + trimmed[i] for i in idx])
            uncond_logits = self._padded_logits(
                [[self.sep_id] + trimmed[i] for i in idx]
            )
            for row, i in enumerate(idx):
                y = torch.tensor(trimmed[i], device=cond_logits.device)
                first = len(context[i]) - 1
                ce, entropy = response_token_stats(
                    cond_logits[row, first : first + len(y)], y
                )
                ce_uncond, _ = response_token_stats(uncond_logits[row, : len(y)], y)
                cond, uncond = float(ce.mean()), float(ce_uncond.mean())
                out[i] = (
                    len(bodies[i]),
                    len(targets[i]),
                    float(np.exp(cond)),
                    cond / max(uncond, _EPS),
                    float(entropy.mean()),
                    type_token_ratio(trimmed[i]),
                )
            done[idx] = True
            del cond_logits, uncond_logits
            if step % save_every == 0:
                flush()
        flush()
        return pd.DataFrame(out, columns=["L_x", "L_y", "PPL", "IFD", "H_y", "TTR"])


def build_feature_frame(raw: pd.DataFrame, d_cos: np.ndarray) -> pd.DataFrame:
    """Combine extractor output with ``d_cos`` into the 6-feature frame."""
    if len(raw) != len(d_cos):
        raise ValueError("d_cos must align with the extracted rows")
    frame = raw[["L_x", "L_y", "PPL", "IFD", "H_y"]].copy()
    frame["D_div"] = raw["TTR"].to_numpy() * np.asarray(d_cos, dtype=np.float64)
    return frame[list(FEATURE_NAMES)]


def fit_normalization(
    matrix: np.ndarray, clip_percentiles: Sequence[float] = (1, 99)
) -> dict[str, dict[str, float]]:
    """Compute per-feature clip bounds and post-clip min/max."""
    low, high = clip_percentiles
    stats: dict[str, dict[str, float]] = {}
    for col, name in enumerate(FEATURE_NAMES):
        values = matrix[:, col]
        values = values[np.isfinite(values)]
        clip_lo, clip_hi = np.percentile(values, [low, high])
        clipped = np.clip(values, clip_lo, clip_hi)
        stats[name] = {
            "clip_low": float(clip_lo),
            "clip_high": float(clip_hi),
            "min": float(clipped.min()),
            "max": float(clipped.max()),
            "median": float(np.median(values)),
        }
    return stats


def apply_normalization(
    matrix: np.ndarray, stats: dict[str, dict[str, float]]
) -> np.ndarray:
    """Clip and min-max scale to ``[0, 1]`` with precomputed ``stats``.

    Non-finite entries are replaced by the feature median; constant features
    become 0.
    """
    out = np.empty_like(matrix, dtype=np.float64)
    for col, name in enumerate(FEATURE_NAMES):
        s = stats[name]
        values = np.where(np.isfinite(matrix[:, col]), matrix[:, col], s["median"])
        values = np.clip(values, s["clip_low"], s["clip_high"])
        span = s["max"] - s["min"]
        out[:, col] = (values - s["min"]) / span if span > _EPS else 0.0
    return np.clip(out, 0.0, 1.0)


def clip_and_normalize(
    features: pd.DataFrame,
    clip_percentiles: Sequence[float] = (1, 99),
    normalization: str = "minmax",
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Percentile-clip then min-max normalize the 6-feature frame.

    Returns:
        ``(normalized_frame, stats)``; ``stats`` can be reused with
        :func:`apply_normalization` and is saved alongside the tables.
    """
    if normalization != "minmax":
        raise ValueError(f"Unsupported normalization {normalization!r}")
    matrix = features[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        warnings.warn(
            "Non-finite feature values found; replacing with feature medians.",
            stacklevel=2,
        )
    stats = fit_normalization(matrix, clip_percentiles)
    normalized = pd.DataFrame(
        apply_normalization(matrix, stats),
        columns=list(FEATURE_NAMES),
        index=features.index,
    )
    return normalized, stats


def save_feature_tables(
    ids: Sequence[str],
    raw: pd.DataFrame,
    normalized: pd.DataFrame,
    stats: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write raw/normalized feature tables and normalization stats."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "raw": directory / "features_raw.parquet",
        "normalized": directory / "features_normalized.parquet",
        "stats": directory / "normalization_stats.json",
    }
    for key, frame in (("raw", raw), ("normalized", normalized)):
        table = frame.reset_index(drop=True)
        table.insert(0, "id", list(ids))
        table.to_parquet(paths[key], index=False)
    paths["stats"].write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return paths


def run_feature_pipeline(
    ids: Sequence[str],
    prompts: Sequence[str],
    responses: Sequence[str],
    d_cos: np.ndarray,
    config: ConfigLoader | None = None,
    device: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Extract, clip/normalize and save the features under ``data/processed/``.

    Returns:
        ``(raw_features, normalized_features, saved_paths)``.
    """
    config = config or ConfigLoader()
    pre = config.section("preprocessing")
    extractor = FeatureExtractor(
        model_name=config.get("models", "proxy_model"),
        device=device,
        batch_size=int(pre.get("feature_batch_size", 8)),
        max_prompt_tokens=int(pre.get("max_prompt_tokens", 512)),
        max_response_tokens=int(pre.get("max_response_tokens", 512)),
    )
    raw = build_feature_frame(
        extractor.extract(
            prompts, responses, checkpoint=config.processed_dir / "features_partial.npz"
        ),
        d_cos,
    )
    normalized, stats = clip_and_normalize(
        raw, pre["clip_percentiles"], pre["normalization"]
    )
    paths = save_feature_tables(ids, raw, normalized, stats, config.processed_dir)
    (config.processed_dir / "features_partial.npz").unlink(missing_ok=True)
    return raw, normalized, paths
