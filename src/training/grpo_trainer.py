"""GRPO alignment against a frozen 4-bit reward model.

For every UltraFeedback prompt ``G`` completions are sampled from the policy,
scored by the frozen ``Ray2333/GRM-Llama3-8B-rewardmodel-ft`` reward model and
turned into group-relative advantages ``A = (r - mean_group) / (std_group + eps)``.
Each generation batch is used for a single gradient step (strictly on-policy,
ratio = 1 with gradient ``A * grad log pi``), with a per-token k3 KL penalty
``beta * (exp(d) - d - 1)``, ``d = log pi_ref - log pi``, against the frozen SFT
reference adapter. Produces ``Model_IFD-GRPO`` and ``Model_GP-GRPO``.
"""

from __future__ import annotations

import argparse
import gc
import json
from collections.abc import Callable, Sequence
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
    collate,
    count_parameters,
    load_train_state,
    lr_at,
    model_device,
    sample_completions,
    save_adapter,
    save_train_state,
    token_logprobs,
    trainable_parameters,
)

RewardFn = Callable[[Sequence[str], Sequence[str]], Sequence[float]]


@dataclass
class GRPOSettings:
    """GRPO hyperparameters (``alignment.grpo``)."""

    num_generations: int = 4
    lr: float = 5e-6
    beta: float = 0.04
    max_completion_length: int = 256
    prompts_per_step: int = 4
    micro_batch_size: int = 4
    temperature: float = 1.0
    top_p: float = 1.0
    max_steps: int | None = None
    max_prompt_tokens: int = 256
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.05
    save_every_steps: int = 25
    seed: int = 42

    @classmethod
    def from_config(cls, config: Any) -> GRPOSettings:
        """Read settings from a ``ConfigLoader``."""
        al = config.section("alignment")
        cfg = al["grpo"]
        return cls(
            num_generations=int(cfg["num_generations"]),
            lr=float(cfg["learning_rate"]),
            beta=float(cfg["beta"]),
            max_completion_length=int(cfg["max_completion_length"]),
            prompts_per_step=int(cfg.get("prompts_per_step", 4)),
            micro_batch_size=int(cfg.get("micro_batch_size", 4)),
            temperature=float(cfg.get("temperature", 1.0)),
            top_p=float(cfg.get("top_p", 1.0)),
            max_steps=cfg.get("max_steps"),
            max_prompt_tokens=int(al.get("max_prompt_tokens", 256)),
            max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
            save_every_steps=int(al.get("save_every_steps", 25)),
            seed=config.seed,
        )


def group_advantages(rewards: Any, eps: float = 1e-4) -> Any:
    """Group-normalised advantages for rewards of shape ``(P, G)``."""
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True) if rewards.shape[1] > 1 else 0 * mean
    return (rewards - mean) / (std + eps)


def grpo_token_loss(
    policy_logp: Any, ref_logp: Any, advantages: Any, mask: Any, beta: float
) -> tuple[Any, Any]:
    """Per-sequence GRPO loss (mean over tokens) and mean token KL (k3).

    Args:
        policy_logp, ref_logp: ``(B, T)`` token log-probs.
        advantages: ``(B,)`` group-relative advantages.
        mask: ``(B, T)`` response-token mask.
        beta: KL coefficient.
    """
    import torch

    mask = mask.to(policy_logp.dtype)
    ratio = torch.exp(policy_logp - policy_logp.detach())  # == 1, keeps gradient
    delta = ref_logp - policy_logp
    kl = torch.exp(delta) - delta - 1.0
    per_token = -(ratio * advantages[:, None]) + beta * kl
    denom = mask.sum(dim=1).clamp(min=1)
    loss = (per_token * mask).sum(dim=1) / denom
    mean_kl = (kl.detach() * mask).sum() / mask.sum().clamp(min=1)
    return loss, mean_kl


class GRMRewardModel:
    """Frozen (4-bit) sequence-classification reward model."""

    def __init__(
        self, model: Any, tokenizer: Any, batch_size: int = 4, max_length: int = 1536
    ) -> None:
        """Freeze ``model`` and store the tokenizer."""
        self.model = model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length

    @classmethod
    def from_pretrained(cls, name: str, quantize: bool = True, **kwargs: Any) -> GRMRewardModel:
        """Load the reward model (NF4 4-bit on CUDA)."""
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        cuda = torch.cuda.is_available()
        load: dict[str, Any] = {"num_labels": 1}
        if quantize and cuda:
            load["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            load["device_map"] = {"": 0}
        else:
            load["torch_dtype"] = torch.bfloat16 if cuda else torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(name, **load)
        tokenizer = AutoTokenizer.from_pretrained(name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
        return cls(model, tokenizer, **kwargs)

    def score(self, prompts: Sequence[str], responses: Sequence[str]) -> list[float]:
        """Scalar reward of every ``(prompt, response)`` pair."""
        import torch

        texts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}, {"role": "assistant", "content": r}],
                tokenize=False,
            )
            for p, r in zip(prompts, responses)
        ]
        device = model_device(self.model)
        out: list[float] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                enc = self.tokenizer(
                    texts[start : start + self.batch_size],
                    return_tensors="pt", padding=True, truncation=True,
                    max_length=self.max_length, add_special_tokens=False,
                ).to(device)
                logits = self.model(**enc).logits
                out.extend(logits[:, 0].float().cpu().tolist())
        return out

    __call__ = score


def run_grpo(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    reward_fn: RewardFn,
    settings: GRPOSettings,
    out_dir: str | Path,
    name: str,
    resume: bool = True,
    log: Any = print,
) -> dict[str, Any]:
    """Run GRPO on the ``default`` adapter (resumable)."""
    import torch

    out = Path(out_dir)
    summary_path = out / "summary.json"
    if resume and summary_path.exists():
        log(f"[{name}] zaten tamamlandı, atlanıyor")
        return json.loads(summary_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)

    n, per_step, group = len(prompts), settings.prompts_per_step, settings.num_generations
    total_steps = n // per_step
    if settings.max_steps:
        total_steps = min(total_steps, int(settings.max_steps))
    order = np.random.default_rng(settings.seed).permutation(n)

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
    device = model_device(model)

    while state["step"] < total_steps:
        step = state["step"]
        batch_prompts = [prompts[i] for i in order[step * per_step : (step + 1) * per_step]]
        torch.manual_seed(settings.seed * 100003 + step)
        comps = sample_completions(
            model, tokenizer, batch_prompts, group,
            settings.max_completion_length, True, settings.temperature,
            settings.top_p, settings.max_prompt_tokens,
        )
        rep_prompts = [p for p in batch_prompts for _ in range(group)]
        rewards = torch.tensor(
            list(reward_fn(rep_prompts, [c.text for c in comps])), dtype=torch.float32
        )
        adv = group_advantages(rewards.view(len(batch_prompts), group)).view(-1)

        lr = lr_at(step, total_steps, settings.lr, settings.warmup_ratio)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total_loss, total_kl = 0.0, 0.0
        for start in range(0, len(comps), settings.micro_batch_size):
            chunk = comps[start : start + settings.micro_batch_size]
            enc = [
                (np.asarray(c.prompt_ids + c.completion_ids, dtype=np.int32),
                 len(c.prompt_ids))
                for c in chunk
            ]
            ids, attn, resp = collate(enc, pad, device)
            mask = resp[:, 1:]
            with torch.no_grad(), adapter_scope(model, REF_ADAPTER):
                ref_lp = token_logprobs(model, ids, attn)
            pol_lp = token_logprobs(model, ids, attn)
            loss, kl = grpo_token_loss(
                pol_lp, ref_lp,
                adv[start : start + len(chunk)].to(device), mask, settings.beta,
            )
            (loss.sum() / len(comps)).backward()
            total_loss += float(loss.sum().detach()) / len(comps)
            total_kl += float(kl) * len(chunk) / len(comps)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, settings.max_grad_norm)
        optimizer.step()
        state["step"] = step + 1
        history.append({
            "type": "train", "step": state["step"], "lr": lr,
            "loss": total_loss, "kl": total_kl, "grad_norm": float(grad_norm),
            "reward_mean": float(rewards.mean()), "reward_std": float(rewards.std()),
            "completion_tokens": float(np.mean([len(c.completion_ids) for c in comps])),
            "finished_frac": float(np.mean([c.finished for c in comps])),
        })
        if state["step"] % 5 == 0 or state["step"] == total_steps:
            h = history[-1]
            log(f"[{name}] step {state['step']}/{total_steps} "
                f"reward={h['reward_mean']:.3f} kl={h['kl']:.4f} "
                f"len={h['completion_tokens']:.0f}")
        if state["step"] < total_steps and state["step"] % settings.save_every_steps == 0:
            tracker.update()
            state.update(seconds=tracker.seconds, peak_vram_gb=tracker.peak_vram_gb)
            save_train_state(state_path, model, optimizer, state)
    tracker.stop()

    rewards_hist = [h["reward_mean"] for h in history]
    summary = {
        "model": name,
        "method": "GRPO",
        "beta": settings.beta,
        "num_generations": group,
        "n_prompts": total_steps * per_step,
        "steps": total_steps,
        "initial_reward": float(np.mean(rewards_hist[:10])),
        "final_reward": float(np.mean(rewards_hist[-10:])),
        "final_kl": float(np.mean([h["kl"] for h in history[-10:]])),
        "mean_completion_tokens": float(np.mean([h["completion_tokens"] for h in history])),
        "trainable_params": count_parameters(model)["trainable"],
        **tracker.report(),
    }
    save_adapter(model, out / "adapter")
    atomic_write_json(out / "history.json", history)
    atomic_write_json(summary_path, summary)
    state_path.unlink(missing_ok=True)
    log(f"[{name}] bitti: {summary}")
    return summary


def train_grpo(
    backbone: str,
    config: Any,
    reward_fn: RewardFn | None = None,
    prompts: Sequence[str] | None = None,
    resume: bool = True,
    log: Any = print,
) -> dict[str, Any]:
    """Load ``backbone`` and run GRPO (loads the reward model if not given)."""
    import torch

    from src.utils.reproducibility import set_seed

    name = aligned_model_name(backbone, "grpo")
    out = alignment_output_dir(config, name)
    if resume and (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if prompts is None:
        prompts = [d["prompt"] for d in load_preference_data(config)]
    owns_reward = reward_fn is None
    if owns_reward:
        reward_fn = GRMRewardModel.from_pretrained(config.get("models", "reward_model"))
    set_seed(config.seed)
    model, tokenizer = prepare_policy(config, backbone)
    try:
        return run_grpo(
            model, tokenizer, prompts, reward_fn, GRPOSettings.from_config(config),
            out, name, resume=resume, log=log,
        )
    finally:
        del model
        if owns_reward:
            del reward_fn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: ``python -m src.training.grpo_trainer --backbones IFD1k GP-Strat1k``."""
    from src.utils.config_loader import ConfigLoader

    parser = argparse.ArgumentParser(description="GRPO training")
    parser.add_argument("--config", default=None)
    parser.add_argument("--backbones", nargs="*", default=None)
    add_resume_argument(parser)
    args = parser.parse_args(argv)
    config = ConfigLoader(args.config)
    prompts = [d["prompt"] for d in load_preference_data(config)]
    reward = GRMRewardModel.from_pretrained(config.get("models", "reward_model"))
    for backbone in args.backbones or config.get("alignment", "backbones"):
        train_grpo(backbone, config, reward, prompts, resume=args.resume)


if __name__ == "__main__":
    main()
