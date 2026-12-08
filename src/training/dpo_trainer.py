"""DPO and length-regularised R-DPO on top of the SFT backbones.

Standard DPO:    ``L = -log sigma( beta * [(log pi_w - log ref_w) - (log pi_l - log ref_l)] )``

R-DPO adds a length penalty inside the sigmoid:

    ``L = -log sigma( beta * [...] - alpha * (|y_w| - |y_l|) )``

The reference policy is the frozen copy of the SFT adapter (``ref``), the
trained policy is the ``default`` adapter initialised from the same SFT weights.
Produces ``Model_IFD-DPO``, ``Model_GP-DPO`` (alpha=0) and ``Model_IFD-RDPO``,
``Model_GP-RDPO`` (alpha>0).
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

from src.evaluation.metrics import ResourceTracker
from src.training.common import (
    aligned_model_name,
    alignment_output_dir,
    load_preference_data,
    prepare_policy,
)
from src.utils.checkpoint_io import add_resume_argument, atomic_write_json
from src.utils.modeling import (
    REF_ADAPTER,
    adapter_scope,
    count_parameters,
    encode_example,
    load_train_state,
    lr_at,
    save_adapter,
    save_train_state,
    sequence_logprob_sums,
    trainable_parameters,
)

Triple = tuple[str, str, str]  # (prompt, chosen, rejected)


@dataclass
class DPOSettings:
    """DPO / R-DPO hyperparameters (``alignment.dpo`` / ``alignment.r_dpo``)."""

    beta: float = 0.1
    alpha: float = 0.0
    lr: float = 5e-6
    epochs: int = 1
    batch_size: int = 16
    micro_batch_size: int = 2
    max_length: int = 768
    max_prompt_tokens: int = 256
    max_steps: int | None = None
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    save_every_steps: int = 25
    seed: int = 42

    @classmethod
    def from_config(cls, config: Any, method: str = "dpo") -> DPOSettings:
        """``method`` is ``"dpo"`` (alpha=0) or ``"rdpo"`` (alpha from config)."""
        al = config.section("alignment")
        cfg = al["dpo"]
        alpha = float(al["r_dpo"]["alpha"]) if method == "rdpo" else 0.0
        return cls(
            beta=float(cfg["beta"]),
            alpha=alpha,
            lr=float(cfg["learning_rate"]),
            epochs=int(cfg["epochs"]),
            batch_size=int(cfg.get("batch_size", 16)),
            micro_batch_size=int(cfg.get("micro_batch_size", 2)),
            max_length=int(cfg.get("max_length", 768)),
            max_prompt_tokens=int(al.get("max_prompt_tokens", 256)),
            max_steps=cfg.get("max_steps"),
            max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
            save_every_steps=int(al.get("save_every_steps", 25)),
            seed=config.seed,
        )


def dpo_loss(
    policy_w: Any,
    policy_l: Any,
    ref_w: Any,
    ref_l: Any,
    beta: float,
    alpha: float = 0.0,
    len_w: Any | None = None,
    len_l: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Per-example DPO / R-DPO loss.

    Args:
        policy_w, policy_l: Summed response log-probs of chosen / rejected.
        ref_w, ref_l: Same under the reference policy.
        beta: KL strength.
        alpha: Length penalty (0 = standard DPO).
        len_w, len_l: Response token counts ``|y_w|``, ``|y_l|``.

    Returns:
        ``(loss, stats)`` with ``loss`` of shape ``(B,)``.
    """
    import torch

    margin = beta * ((policy_w - ref_w) - (policy_l - ref_l))
    logits = margin
    if alpha and len_w is not None and len_l is not None:
        logits = margin - alpha * (len_w - len_l)
    loss = -torch.nn.functional.logsigmoid(logits)
    stats = {
        "margin": margin.detach(),
        "accuracy": (margin.detach() > 0).float(),
        "reward_chosen": (beta * (policy_w - ref_w)).detach(),
        "reward_rejected": (beta * (policy_l - ref_l)).detach(),
    }
    return loss, stats


def run_dpo(
    model: Any,
    tokenizer: Any,
    triples: Sequence[Triple],
    settings: DPOSettings,
    out_dir: str | Path,
    name: str,
    resume: bool = True,
    log: Any = print,
) -> dict[str, Any]:
    """Train the ``default`` adapter with DPO / R-DPO (resumable)."""
    import torch

    out = Path(out_dir)
    summary_path = out / "summary.json"
    if resume and summary_path.exists():
        log(f"[{name}] zaten tamamlandı, atlanıyor")
        return json.loads(summary_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)

    def enc(prompt: str, response: str) -> Any:
        return encode_example(
            tokenizer, prompt, response, settings.max_length, settings.max_prompt_tokens
        )

    chosen = [enc(p, c) for p, c, _ in triples]
    rejected = [enc(p, r) for p, _, r in triples]
    n = len(triples)
    steps_per_epoch = math.ceil(n / settings.batch_size)
    total_steps = steps_per_epoch * settings.epochs
    if settings.max_steps:
        total_steps = min(total_steps, int(settings.max_steps))

    params = trainable_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=settings.lr, weight_decay=0.0)
    state: dict[str, Any] = {
        "step": 0, "history": [], "seconds": 0.0, "peak_vram_gb": 0.0,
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
    pad = tokenizer.pad_token_id
    while state["step"] < total_steps:
        step = state["step"]
        epoch, offset = divmod(step, steps_per_epoch)
        perm = np.random.default_rng(settings.seed + epoch).permutation(n)
        idx = perm[offset * settings.batch_size : (offset + 1) * settings.batch_size]
        lr = lr_at(step, total_steps, settings.lr, settings.warmup_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "accuracy": 0.0, "margin": 0.0, "len_w": 0.0, "len_l": 0.0}
        for start in range(0, len(idx), settings.micro_batch_size):
            part = idx[start : start + settings.micro_batch_size]
            seqs = [chosen[i] for i in part] + [rejected[i] for i in part]
            with torch.no_grad(), adapter_scope(model, REF_ADAPTER):
                ref_sum, _ = sequence_logprob_sums(model, seqs, pad)
            pol_sum, count = sequence_logprob_sums(model, seqs, pad)
            m = len(part)
            loss, stats = dpo_loss(
                pol_sum[:m], pol_sum[m:], ref_sum[:m], ref_sum[m:],
                settings.beta, settings.alpha, count[:m], count[m:],
            )
            (loss.sum() / len(idx)).backward()
            agg["loss"] += float(loss.sum().detach()) / len(idx)
            agg["accuracy"] += float(stats["accuracy"].sum()) / len(idx)
            agg["margin"] += float(stats["margin"].sum()) / len(idx)
            agg["len_w"] += float(count[:m].sum()) / len(idx)
            agg["len_l"] += float(count[m:].sum()) / len(idx)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, settings.max_grad_norm)
        optimizer.step()
        state["step"] = step + 1
        history.append(
            {"type": "train", "step": state["step"], "lr": lr,
             "grad_norm": float(grad_norm), **agg}
        )
        if state["step"] % 10 == 0 or state["step"] == total_steps:
            log(f"[{name}] step {state['step']}/{total_steps} "
                f"loss={agg['loss']:.4f} acc={agg['accuracy']:.2f} "
                f"len_w={agg['len_w']:.0f} len_l={agg['len_l']:.0f}")
        if state["step"] < total_steps and state["step"] % settings.save_every_steps == 0:
            tracker.update()
            state.update(seconds=tracker.seconds, peak_vram_gb=tracker.peak_vram_gb)
            save_train_state(state_path, model, optimizer, state)
    tracker.stop()

    tail = history[-20:]
    summary = {
        "model": name,
        "method": "R-DPO" if settings.alpha else "DPO",
        "beta": settings.beta,
        "alpha": settings.alpha,
        "n_train": n,
        "steps": total_steps,
        "final_loss": float(np.mean([h["loss"] for h in tail])),
        "final_reward_accuracy": float(np.mean([h["accuracy"] for h in tail])),
        "final_margin": float(np.mean([h["margin"] for h in tail])),
        "mean_chosen_tokens": float(np.mean([h["len_w"] for h in history])),
        "mean_rejected_tokens": float(np.mean([h["len_l"] for h in history])),
        "trainable_params": count_parameters(model)["trainable"],
        **tracker.report(),
    }
    save_adapter(model, out / "adapter")
    atomic_write_json(out / "history.json", history)
    atomic_write_json(summary_path, summary)
    state_path.unlink(missing_ok=True)
    log(f"[{name}] bitti: {summary}")
    return summary


def train_dpo(
    backbone: str,
    config: Any,
    method: str = "dpo",
    triples: Sequence[Triple] | None = None,
    resume: bool = True,
    log: Any = print,
) -> dict[str, Any]:
    """Load ``backbone`` and run DPO (``method="dpo"``) or R-DPO (``"rdpo"``)."""
    import torch

    from src.utils.reproducibility import set_seed

    name = aligned_model_name(backbone, method)
    out = alignment_output_dir(config, name)
    if resume and (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if triples is None:
        data = load_preference_data(config)
        triples = [(d["prompt"], d["chosen"], d["rejected"]) for d in data]
    set_seed(config.seed)
    model, tokenizer = prepare_policy(config, backbone)
    try:
        return run_dpo(
            model, tokenizer, triples, DPOSettings.from_config(config, method),
            out, name, resume=resume, log=log,
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: ``python -m src.training.dpo_trainer --backbones IFD1k GP-Strat1k``."""
    from src.utils.config_loader import ConfigLoader

    parser = argparse.ArgumentParser(description="DPO / R-DPO training")
    parser.add_argument("--config", default=None)
    parser.add_argument("--backbones", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=["dpo", "rdpo"])
    add_resume_argument(parser)
    args = parser.parse_args(argv)
    config = ConfigLoader(args.config)
    data = load_preference_data(config)
    triples = [(d["prompt"], d["chosen"], d["rejected"]) for d in data]
    for backbone in args.backbones or config.get("alignment", "backbones"):
        for method in args.methods:
            train_dpo(backbone, config, method, triples, resume=args.resume)


if __name__ == "__main__":
    main()
