"""Shared model / tokenization helpers for training and evaluation.

* 4-bit (NF4) QLoRA base-model loading (falls back to plain dtype without CUDA),
* LoRA attachment, SFT-policy + frozen-reference double adapter loading,
* prompt/response encoding with response-only loss masks,
* per-token log-probabilities, sampling, LR schedule, resumable train state.

``torch``/``transformers``/``peft`` are imported lazily so that the pure
helpers can be imported on machines without them.
"""

from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.preprocessing.feature_extraction import PROMPT_FOOTER, PROMPT_HEADER

POLICY_ADAPTER = "default"
REF_ADAPTER = "ref"
Encoded = tuple[np.ndarray, int]  # (token ids, number of prompt tokens)


def format_prompt(prompt: str) -> str:
    """Instruction template shared by every stage of the project."""
    return PROMPT_HEADER + prompt + PROMPT_FOOTER


def load_tokenizer(name_or_path: str) -> Any:
    """Load a tokenizer and make sure it has a pad token."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(
    name_or_path: str,
    quantize: bool = True,
    gradient_checkpointing: bool = False,
    dtype: Any | None = None,
) -> Any:
    """Load the causal LM (4-bit NF4 + double quant on CUDA when ``quantize``).

    Without CUDA the model is loaded in float32 (used by CPU unit tests).
    """
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    cuda = torch.cuda.is_available()
    kwargs: dict[str, Any] = {}
    use_4bit = quantize and cuda
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["torch_dtype"] = dtype or (torch.bfloat16 if cuda else torch.float32)
        if cuda:
            kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(name_or_path, **kwargs)
    if use_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    model.config.use_cache = False
    return model


def attach_new_lora(model: Any, cfg: dict[str, Any]) -> Any:
    """Wrap ``model`` with a fresh trainable LoRA adapter (``sft`` config keys)."""
    from peft import LoraConfig, get_peft_model

    lora = LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=list(cfg.get("lora_target_modules", ["q_proj", "v_proj"])),
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


def load_policy_with_ref(
    base_model: Any, adapter_dir: str | Path, trainable: bool = True
) -> Any:
    """Load an SFT adapter twice: trainable ``default`` + frozen ``ref``.

    The frozen copy is the reference policy for DPO / GRPO KL terms; switch
    with :func:`adapter_scope`.
    """
    from peft import PeftModel

    model = PeftModel.from_pretrained(
        base_model, str(adapter_dir), is_trainable=trainable
    )
    model.load_adapter(str(adapter_dir), adapter_name=REF_ADAPTER, is_trainable=False)
    model.set_adapter(POLICY_ADAPTER)
    return model


@contextmanager
def adapter_scope(
    model: Any, name: str, restore: str = POLICY_ADAPTER
) -> Iterator[Any]:
    """Temporarily activate adapter ``name`` (e.g. the frozen reference)."""
    model.set_adapter(name)
    try:
        yield model
    finally:
        model.set_adapter(restore)


def trainable_parameters(model: Any) -> list[Any]:
    """Parameters with ``requires_grad`` (the active LoRA adapter)."""
    return [p for p in model.parameters() if p.requires_grad]


def count_parameters(model: Any) -> dict[str, int]:
    """Trainable and total parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable": trainable, "total": total}


def model_device(model: Any) -> Any:
    """Device of the first parameter."""
    return next(model.parameters()).device


# ---- encoding ---------------------------------------------------------------
def encode_prompt_ids(
    tokenizer: Any, prompt: str, max_prompt_tokens: int
) -> list[int]:
    """Template-wrapped prompt ids; the prompt *body* is truncated if too long."""
    head = tokenizer(PROMPT_HEADER, add_special_tokens=False)["input_ids"]
    foot = tokenizer(PROMPT_FOOTER, add_special_tokens=False)["input_ids"]
    body = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    room = max(1, max_prompt_tokens - len(head) - len(foot))
    return head + body[:room] + foot


def encode_example(
    tokenizer: Any,
    prompt: str,
    response: str,
    max_length: int,
    max_prompt_tokens: int,
) -> Encoded:
    """``prompt + response + EOS`` ids and the prompt length (loss mask start)."""
    prompt_ids = encode_prompt_ids(tokenizer, prompt, max_prompt_tokens)
    resp_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
    resp_ids = resp_ids[: max(1, max_length - len(prompt_ids) - 1)]
    resp_ids = [*resp_ids, tokenizer.eos_token_id]
    return np.asarray(prompt_ids + resp_ids, dtype=np.int32), len(prompt_ids)


def collate(
    encoded: Sequence[Encoded], pad_id: int, device: Any
) -> tuple[Any, Any, Any]:
    """Right-pad to ``input_ids``, ``attention_mask``, ``response_mask``."""
    import torch

    width = max(len(ids) for ids, _ in encoded)
    ids = np.full((len(encoded), width), pad_id, dtype=np.int64)
    attn = np.zeros((len(encoded), width), dtype=np.int64)
    resp = np.zeros((len(encoded), width), dtype=np.int64)
    for row, (seq, n_prompt) in enumerate(encoded):
        ids[row, : len(seq)] = seq
        attn[row, : len(seq)] = 1
        resp[row, n_prompt : len(seq)] = 1
    return tuple(  # type: ignore[return-value]
        torch.from_numpy(a).to(device) for a in (ids, attn, resp)
    )


def token_logprobs(model: Any, ids: Any, attn: Any) -> Any:
    """Log-prob of every next token, shape ``(B, T-1)`` (fp32)."""
    import torch

    logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1].float()
    target = ids[:, 1:]
    nll = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), target.reshape(-1), reduction="none"
    )
    return -nll.view(target.shape)


def sequence_logprob_sums(
    model: Any, encoded: Sequence[Encoded], pad_id: int
) -> tuple[Any, Any]:
    """Summed response log-prob and response-token count per example."""
    ids, attn, resp = collate(encoded, pad_id, model_device(model))
    logp = token_logprobs(model, ids, attn)
    mask = resp[:, 1:].to(logp.dtype)
    return (logp * mask).sum(dim=1), mask.sum(dim=1)


# ---- sampling -----------------------------------------------------------------
@dataclass
class Completion:
    """One sampled/greedy completion."""

    prompt_ids: list[int]
    completion_ids: list[int]
    finished: bool
    text: str


def sample_completions(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    num_return: int = 1,
    max_new_tokens: int = 256,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_prompt_tokens: int = 256,
) -> list[Completion]:
    """Generate ``num_return`` completions per prompt (left-padded batch).

    Output order: all completions of prompt 0, then prompt 1, ...  Completions
    are cut after the first EOS (inclusive).
    """
    import torch

    device = model_device(model)
    pad = tokenizer.pad_token_id
    eos = tokenizer.eos_token_id
    prompt_ids = [
        encode_prompt_ids(tokenizer, p, max_prompt_tokens) for p in prompts
    ]
    width = max(len(p) for p in prompt_ids)
    ids = np.full((len(prompt_ids), width), pad, dtype=np.int64)
    attn = np.zeros_like(ids)
    for row, seq in enumerate(prompt_ids):
        ids[row, width - len(seq) :] = seq
        attn[row, width - len(seq) :] = 1

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_return_sequences": num_return,
        "pad_token_id": pad,
        "eos_token_id": eos,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=0)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model.generate(
            input_ids=torch.from_numpy(ids).to(device),
            attention_mask=torch.from_numpy(attn).to(device),
            **gen_kwargs,
        )
    if was_training:
        model.train()

    completions: list[Completion] = []
    for row in range(out.shape[0]):
        tokens = out[row, width:].tolist()
        finished = eos in tokens
        if finished:
            tokens = tokens[: tokens.index(eos) + 1]
        text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        completions.append(
            Completion(prompt_ids[row // num_return], tokens, finished, text)
        )
    return completions


# ---- schedule and resumable state ------------------------------------------------
def lr_at(step: int, total_steps: int, base_lr: float, warmup_ratio: float) -> float:
    """Linear warm-up followed by cosine decay to 10% of ``base_lr``."""
    warmup = max(1, int(round(total_steps * warmup_ratio)))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def save_train_state(
    path: str | Path,
    model: Any,
    optimizer: Any,
    state: dict[str, Any],
    adapter_name: str = POLICY_ADAPTER,
) -> None:
    """Atomically save adapter weights, optimizer, RNG state and loop state."""
    import torch
    from peft import get_peft_model_state_dict

    adapter = get_peft_model_state_dict(model, adapter_name=adapter_name)
    payload = {
        "adapter": {k: v.detach().cpu() for k, v in adapter.items()},
        "optimizer": optimizer.state_dict(),
        "state": state,
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    torch.save(payload, tmp)
    for attempt in range(5):
        try:
            os.replace(tmp, target)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


def load_train_state(
    path: str | Path,
    model: Any,
    optimizer: Any,
    adapter_name: str = POLICY_ADAPTER,
) -> dict[str, Any] | None:
    """Restore :func:`save_train_state`; returns the loop state or ``None``."""
    import torch
    from peft import set_peft_model_state_dict

    target = Path(path)
    if not target.exists():
        return None
    payload = torch.load(target, map_location="cpu", weights_only=False)
    set_peft_model_state_dict(model, payload["adapter"], adapter_name=adapter_name)
    optimizer.load_state_dict(payload["optimizer"])
    rng = payload["rng"]
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    return payload["state"]


def save_adapter(model: Any, out_dir: str | Path, adapter: str = POLICY_ADAPTER) -> None:
    """Save one adapter in PEFT format directly under ``out_dir``."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), selected_adapters=[adapter])
