"""QLoRA SFT of Qwen2.5-3B-Base for the five data-selection variants.

Variants: ``Full`` (whole pool), ``Rand1k``, ``IFD1k`` (top-1k IFD),
``GP-Top1k`` (global top-1k of f_GP*) and ``GP-Strat1k`` (20 x 50 stratified).
Every run logs train/validation loss curves, peak VRAM and wall time and can
resume from an intermediate checkpoint (``resume=True``).

CLI: ``python -m src.training.sft_trainer [--variants IFD1k GP-Strat1k] [--resume]``
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import ResourceTracker
from src.utils.checkpoint_io import add_resume_argument, atomic_write_json
from src.utils.modeling import (
    POLICY_ADAPTER,
    attach_new_lora,
    collate,
    count_parameters,
    encode_example,
    load_base_model,
    load_tokenizer,
    load_train_state,
    lr_at,
    model_device,
    save_adapter,
    save_train_state,
    token_logprobs,
    trainable_parameters,
)

SFT_VARIANTS = ("Full", "Rand1k", "IFD1k", "GP-Top1k", "GP-Strat1k")
Pair = tuple[str, str]


def model_name(variant: str) -> str:
    """Display name, e.g. ``Model_SFT-GP-Strat1k``."""
    return f"Model_SFT-{variant}"


@dataclass
class SFTSettings:
    """SFT hyperparameters (``sft`` section of ``config.yaml``)."""

    epochs: int = 3
    lr: float = 2e-4
    batch_size: int = 16
    micro_batch_size: int = 4
    max_length: int = 1024
    max_prompt_tokens: int = 512
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    eval_every_steps: int = 20
    save_every_steps: int = 50
    seed: int = 42

    @classmethod
    def from_config(cls, config: Any) -> SFTSettings:
        """Read settings from a ``ConfigLoader``."""
        cfg = config.section("sft")
        return cls(
            epochs=int(cfg["epochs"]),
            lr=float(cfg["lr"]),
            batch_size=int(cfg.get("batch_size", 16)),
            micro_batch_size=int(cfg.get("micro_batch_size", 4)),
            max_length=int(cfg.get("max_length", 1024)),
            max_prompt_tokens=int(cfg.get("max_prompt_tokens", 512)),
            warmup_ratio=float(cfg.get("warmup_ratio", 0.03)),
            weight_decay=float(cfg.get("weight_decay", 0.0)),
            max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
            eval_every_steps=int(cfg.get("eval_every_steps", 20)),
            save_every_steps=int(cfg.get("save_every_steps", 50)),
            seed=config.seed,
        )


# ---- data selection ---------------------------------------------------------------
def select_variant_ids(
    variant: str,
    pool: pd.DataFrame,
    features: pd.DataFrame | None,
    processed_dir: Path,
    subset_size: int = 1000,
    seed: int = 42,
    full_max_samples: int | None = None,
) -> list[str]:
    """Sample ids of the pool used to train ``variant``."""
    if variant not in SFT_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected {SFT_VARIANTS}")
    ids = pool["id"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    if variant == "Full":
        if full_max_samples and len(ids) > full_max_samples:
            ids = rng.choice(ids, int(full_max_samples), replace=False)
        return ids.tolist()
    if variant == "Rand1k":
        return rng.choice(ids, subset_size, replace=False).tolist()
    if variant == "IFD1k":
        if features is None or "IFD" not in features:
            raise FileNotFoundError("IFD feature table missing (run notebook 01).")
        known = features[features["id"].astype(str).isin(set(ids))]
        top = known.sort_values(["IFD", "id"], ascending=[False, True])
        return top["id"].astype(str).head(subset_size).tolist()
    file = "d_gp_top1k.parquet" if variant == "GP-Top1k" else "d_gp_1k.parquet"
    path = Path(processed_dir) / file
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (run notebook 02 first).")
    return pd.read_parquet(path)["id"].astype(str).tolist()


def pairs_for_ids(pool: pd.DataFrame, ids: Sequence[str]) -> list[Pair]:
    """``(prompt, response)`` pairs for ``ids`` (ids order preserved)."""
    index = pool.assign(id=pool["id"].astype(str)).set_index("id")
    rows = index.loc[list(ids)]
    return list(zip(rows["prompt"], rows["response"]))


# ---- training core ---------------------------------------------------------------------
def evaluate_loss(
    model: Any, tokenizer: Any, pairs: Sequence[Pair], settings: SFTSettings
) -> float:
    """Token-weighted mean response cross-entropy on ``pairs``."""
    import torch

    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(pairs), settings.micro_batch_size):
            chunk = pairs[start : start + settings.micro_batch_size]
            enc = [
                encode_example(
                    tokenizer, p, r, settings.max_length, settings.max_prompt_tokens
                )
                for p, r in chunk
            ]
            ids, attn, resp = collate(enc, tokenizer.pad_token_id, model_device(model))
            mask = resp[:, 1:].float()
            logp = token_logprobs(model, ids, attn)
            total += float(-(logp * mask).sum())
            count += int(mask.sum())
    if was_training:
        model.train()
    return total / max(1, count)


def run_sft(
    model: Any,
    tokenizer: Any,
    train_pairs: Sequence[Pair],
    val_pairs: Sequence[Pair],
    settings: SFTSettings,
    out_dir: str | Path,
    name: str,
    resume: bool = True,
    log: Any = print,
) -> dict[str, Any]:
    """Train a LoRA-wrapped ``model`` and write artefacts to ``out_dir``.

    Artefacts: ``adapter/`` (PEFT), ``history.json``, ``summary.json`` (also the
    "finished" marker) and, while running, ``train_state.pt`` for resuming.
    """
    import torch

    out = Path(out_dir)
    summary_path = out / "summary.json"
    if resume and summary_path.exists():
        log(f"[{name}] zaten tamamlandı, atlanıyor")
        return json.loads(summary_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)

    encoded = [
        encode_example(tokenizer, p, r, settings.max_length, settings.max_prompt_tokens)
        for p, r in train_pairs
    ]
    n = len(encoded)
    steps_per_epoch = math.ceil(n / settings.batch_size)
    total_steps = steps_per_epoch * settings.epochs
    eval_every = max(settings.eval_every_steps, total_steps // 30)

    params = trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        params, lr=settings.lr, weight_decay=settings.weight_decay
    )
    state: dict[str, Any] = {
        "step": 0,
        "history": [],
        "seconds": 0.0,
        "peak_vram_gb": 0.0,
        "tokens_seen": 0,
    }
    state_path = out / "train_state.pt"
    if resume:
        loaded = load_train_state(state_path, model, optimizer)
        if loaded is not None:
            state = loaded
            log(f"[{name}] resume: adım {state['step']}/{total_steps}")

    tracker = ResourceTracker(state["seconds"], state["peak_vram_gb"]).start()
    model.train()
    history: list[dict[str, Any]] = state["history"]
    if state["step"] == 0:
        history.append(
            {"type": "eval", "step": 0, "epoch": 0.0,
             "loss": evaluate_loss(model, tokenizer, val_pairs, settings)}
        )

    pad = tokenizer.pad_token_id
    device = model_device(model)
    while state["step"] < total_steps:
        step = state["step"]
        epoch, offset = divmod(step, steps_per_epoch)
        perm = np.random.default_rng(settings.seed + epoch).permutation(n)
        batch = [
            encoded[i]
            for i in perm[offset * settings.batch_size : (offset + 1) * settings.batch_size]
        ]
        lr = lr_at(step, total_steps, settings.lr, settings.warmup_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        n_tokens = sum(len(seq) - n_prompt for seq, n_prompt in batch)
        loss_value = 0.0
        for start in range(0, len(batch), settings.micro_batch_size):
            chunk = batch[start : start + settings.micro_batch_size]
            ids, attn, resp = collate(chunk, pad, device)
            logp = token_logprobs(model, ids, attn)
            loss = -(logp * resp[:, 1:].float()).sum() / n_tokens
            loss.backward()
            loss_value += float(loss.detach())
        grad_norm = torch.nn.utils.clip_grad_norm_(params, settings.max_grad_norm)
        optimizer.step()
        state["step"] = step + 1
        state["tokens_seen"] += n_tokens
        history.append(
            {"type": "train", "step": state["step"],
             "epoch": state["step"] / steps_per_epoch, "loss": loss_value,
             "lr": lr, "grad_norm": float(grad_norm)}
        )
        done = state["step"] == total_steps
        if state["step"] % eval_every == 0 or state["step"] % steps_per_epoch == 0 or done:
            val = evaluate_loss(model, tokenizer, val_pairs, settings)
            history.append(
                {"type": "eval", "step": state["step"],
                 "epoch": state["step"] / steps_per_epoch, "loss": val}
            )
            log(f"[{name}] step {state['step']}/{total_steps} "
                f"train={loss_value:.4f} val={val:.4f}")
        if not done and state["step"] % settings.save_every_steps == 0:
            tracker.update()
            state.update(seconds=tracker.seconds, peak_vram_gb=tracker.peak_vram_gb)
            save_train_state(state_path, model, optimizer, state)
    tracker.stop()

    train_losses = [h["loss"] for h in history if h["type"] == "train"]
    val_losses = [h["loss"] for h in history if h["type"] == "eval"]
    params_info = count_parameters(model)
    summary = {
        "model": name,
        "n_train": n,
        "epochs": settings.epochs,
        "steps": total_steps,
        "lr": settings.lr,
        "initial_val_loss": val_losses[0],
        "final_val_loss": val_losses[-1],
        "best_val_loss": min(val_losses),
        "final_train_loss": float(np.mean(train_losses[-10:])),
        "tokens_seen": int(state["tokens_seen"]),
        "trainable_params": params_info["trainable"],
        **tracker.report(),
    }
    save_adapter(model, out / "adapter", POLICY_ADAPTER)
    atomic_write_json(out / "history.json", history)
    atomic_write_json(summary_path, summary)
    state_path.unlink(missing_ok=True)
    log(f"[{name}] bitti: {summary}")
    return summary


# ---- orchestration ------------------------------------------------------------------------
def prepare_training_data(config: Any) -> dict[str, Any]:
    """Load the candidate pool, raw features and the D_val-250 loss pairs."""
    from src.utils.data_loader import (
        build_candidate_pool,
        load_val_test_splits,
        to_prompt_response,
    )

    pool = build_candidate_pool(config).to_pandas()
    raw = config.processed_dir / "features_raw.parquet"
    norm = config.processed_dir / "features_normalized.parquet"
    features = None
    for path in (raw, norm):
        if path.exists():
            features = pd.read_parquet(path)
            break
    val, _ = load_val_test_splits(config)
    val_df = to_prompt_response(val, "no_robots").to_pandas()
    return {
        "pool": pool,
        "features": features,
        "val_pairs": list(zip(val_df["prompt"], val_df["response"])),
    }


def sft_output_dir(config: Any, variant: str) -> Path:
    """``outputs/checkpoints/sft/<variant>``."""
    return config.checkpoints_dir / "sft" / variant


def train_variant(
    variant: str,
    config: Any,
    data: dict[str, Any] | None = None,
    resume: bool = True,
    log: Any = print,
) -> dict[str, Any]:
    """Train one SFT variant end-to-end (load -> LoRA -> train -> save)."""
    import torch

    from src.utils.reproducibility import set_seed

    out = sft_output_dir(config, variant)
    if resume and (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text(encoding="utf-8"))
    data = data or prepare_training_data(config)
    cfg = config.section("sft")
    settings = SFTSettings.from_config(config)
    ids = select_variant_ids(
        variant,
        data["pool"],
        data["features"],
        config.processed_dir,
        subset_size=int(cfg.get("subset_size", 1000)),
        seed=config.seed,
        full_max_samples=cfg.get("full_max_samples"),
    )
    train_pairs = pairs_for_ids(data["pool"], ids)
    log(f"[{model_name(variant)}] {len(train_pairs)} örnek")

    set_seed(config.seed)
    target = config.get("models", "target_model")
    tokenizer = load_tokenizer(target)
    base = load_base_model(
        target, quantize=True,
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
    )
    model = attach_new_lora(base, cfg)
    try:
        return run_sft(
            model, tokenizer, train_pairs, data["val_pairs"], settings, out,
            model_name(variant), resume=resume, log=log,
        )
    finally:
        del model, base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def train_all(
    config: Any,
    variants: Sequence[str] | None = None,
    resume: bool = True,
    log: Any = print,
) -> pd.DataFrame:
    """Train every variant sequentially and write ``outputs/tables/sft_runs``."""
    variants = list(variants or config.get("sft", "models"))
    data = prepare_training_data(config)
    rows = [train_variant(v, config, data, resume, log) for v in variants]
    table = pd.DataFrame(rows)
    config.tables_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.tables_dir / "sft_runs.csv", index=False)
    atomic_write_json(config.tables_dir / "sft_runs.json", rows)
    return table


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    from src.utils.config_loader import ConfigLoader

    parser = argparse.ArgumentParser(description="QLoRA SFT variants")
    parser.add_argument("--config", default=None)
    parser.add_argument("--variants", nargs="*", default=None)
    add_resume_argument(parser)
    args = parser.parse_args(argv)
    train_all(ConfigLoader(args.config), args.variants, resume=args.resume)


if __name__ == "__main__":
    main()
