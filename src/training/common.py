"""Shared helpers of the alignment trainers (DPO / R-DPO / GRPO)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.training.sft_trainer import sft_output_dir
from src.utils.data_loader import (
    load_dataset_splits,
    messages_to_pair,
    resolve_split,
)

BACKBONE_SHORT = {
    "IFD1k": "IFD",
    "GP-Strat1k": "GP",
    "GP-Top1k": "GPTop",
    "Rand1k": "Rand",
    "Full": "Full",
}
METHODS = {"grpo": "GRPO", "dpo": "DPO", "rdpo": "RDPO"}


def aligned_model_name(backbone: str, method: str) -> str:
    """``("IFD1k", "grpo") -> "Model_IFD-GRPO"`` (also DPO / RDPO)."""
    return f"Model_{BACKBONE_SHORT.get(backbone, backbone)}-{METHODS[method]}"


def alignment_output_dir(config: Any, name: str) -> Path:
    """``outputs/checkpoints/alignment/<name>``."""
    return config.checkpoints_dir / "alignment" / name


def backbone_adapter_dir(config: Any, backbone: str) -> Path:
    """Directory of the trained SFT adapter of ``backbone``."""
    path = sft_output_dir(config, backbone) / "adapter"
    if not path.exists():
        raise FileNotFoundError(f"SFT adapter missing: {path} (run notebook 03).")
    return path


def load_preference_data(
    config: Any, n: int | None = None, seed: int | None = None
) -> list[dict[str, str]]:
    """Random ``n`` UltraFeedback pairs: ``prompt``, ``chosen``, ``rejected``.

    ``chosen`` / ``rejected`` are the final assistant turns as plain text.
    """
    splits = load_dataset_splits("ultrafeedback_binarized", config)
    name = config.dataset_config("ultrafeedback_binarized")["pref_split"]
    data = splits[resolve_split(splits, name)]
    n = n or int(config.get("alignment", "ultrafeedback_subset"))
    rng = np.random.default_rng(config.seed if seed is None else seed)
    order = rng.permutation(len(data)) if n < len(data) else np.arange(len(data))
    rows: list[dict[str, str]] = []
    for index in order:
        row = data[int(index)]
        chosen = messages_to_pair(row["chosen"])
        rejected = messages_to_pair(row["rejected"])
        if chosen is None or rejected is None:
            continue
        prompt = str(row["prompt"]).strip()
        if not prompt or not chosen[1] or not rejected[1]:
            continue
        rows.append({"prompt": prompt, "chosen": chosen[1], "rejected": rejected[1]})
        if len(rows) >= n:
            break
    return rows


def prepare_policy(
    config: Any, backbone: str, gradient_checkpointing: bool = True
) -> tuple[Any, Any]:
    """Load tokenizer + 4-bit base + (trainable, frozen-ref) SFT adapters."""
    from src.utils.modeling import load_base_model, load_policy_with_ref, load_tokenizer

    target = config.get("models", "target_model")
    tokenizer = load_tokenizer(target)
    base = load_base_model(
        target, quantize=True, gradient_checkpointing=gradient_checkpointing
    )
    model = load_policy_with_ref(base, backbone_adapter_dir(config, backbone))
    return model, tokenizer
