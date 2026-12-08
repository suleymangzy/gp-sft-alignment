"""Tests for SFT / DPO / GRPO loops on a tiny randomly initialised Qwen2 model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("tokenizers")

import torch  # noqa: E402

from src.training.dpo_trainer import DPOSettings, dpo_loss, run_dpo  # noqa: E402
from src.training.grpo_trainer import (  # noqa: E402
    GRPOSettings,
    group_advantages,
    grpo_token_loss,
    run_grpo,
)
from src.training.sft_trainer import SFTSettings, run_sft  # noqa: E402
from src.utils.modeling import (  # noqa: E402
    attach_new_lora,
    load_base_model,
    load_policy_with_ref,
    load_tokenizer,
    lr_at,
    sample_completions,
)

TEXTS = [
    "the quick brown fox jumps over the lazy dog",
    "hello world this is a tiny test corpus",
    "write a short answer about cats and dogs",
    "explain gradient descent in simple words",
]
LORA = {"lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj", "v_proj"]}


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Save a tiny tokenizer + Qwen2 model to disk."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    path = tmp_path_factory.mktemp("tiny")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(TEXTS * 20, trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|endoftext|>"
    )
    fast.save_pretrained(path)
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=len(fast), hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512, eos_token_id=fast.eos_token_id,
        pad_token_id=fast.pad_token_id,
    )
    Qwen2ForCausalLM(cfg).save_pretrained(path)
    return path


def _fresh(tiny_dir: Path):
    tokenizer = load_tokenizer(str(tiny_dir))
    base = load_base_model(str(tiny_dir), quantize=False)
    return attach_new_lora(base, LORA), tokenizer


def _sft(tiny_dir: Path, out: Path, resume: bool = True) -> dict:
    model, tokenizer = _fresh(tiny_dir)
    pairs = [(t, t[::-1]) for t in TEXTS * 2]
    settings = SFTSettings(
        epochs=2, lr=5e-3, batch_size=4, micro_batch_size=2, max_length=96,
        max_prompt_tokens=48, eval_every_steps=2, save_every_steps=2,
    )
    return run_sft(model, tokenizer, pairs, pairs[:4], settings, out, "t",
                   resume=resume, log=lambda *_: None)


def test_lr_schedule() -> None:
    assert lr_at(0, 100, 1.0, 0.1) < lr_at(9, 100, 1.0, 0.1)
    assert lr_at(99, 100, 1.0, 0.1) < 0.2


def test_run_sft_and_resume(tiny_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "sft"
    summary = _sft(tiny_dir, out)
    assert (out / "adapter" / "adapter_config.json").exists()
    assert summary["steps"] == 4
    history = json.loads((out / "history.json").read_text())
    train = [h["loss"] for h in history if h["type"] == "train"]
    assert train[-1] < train[0]
    assert _sft(tiny_dir, out) == summary  # finished marker -> skipped


def test_dpo_loss_alpha() -> None:
    z = torch.zeros(1)
    base, _ = dpo_loss(z + 1, z, z, z, beta=1.0)
    pen, _ = dpo_loss(z + 1, z, z, z, beta=1.0, alpha=0.1,
                      len_w=z + 10, len_l=z)
    assert pen.item() > base.item()
    short, _ = dpo_loss(z + 1, z, z, z, beta=1.0, alpha=0.1,
                        len_w=z, len_l=z + 10)
    assert short.item() < base.item()


def test_group_advantages_and_grpo_loss() -> None:
    adv = group_advantages(torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0]]))
    assert abs(float(adv[0].mean())) < 1e-6
    assert float(adv[1].abs().max()) < 1e-3
    lp = torch.zeros(2, 3, requires_grad=True)
    loss, kl = grpo_token_loss(lp, lp.detach(), torch.tensor([1.0, -1.0]),
                               torch.ones(2, 3), beta=0.04)
    assert float(kl) == pytest.approx(0.0, abs=1e-6)
    loss.sum().backward()
    assert lp.grad[0].sum() < 0 < lp.grad[1].sum()


def test_sample_completions(tiny_dir: Path) -> None:
    model, tokenizer = _fresh(tiny_dir)
    comps = sample_completions(model, tokenizer, TEXTS[:2], 2, 8, True)
    assert len(comps) == 4
    assert all(len(c.completion_ids) <= 8 for c in comps)
    greedy = sample_completions(model, tokenizer, TEXTS[:1], 1, 6, False)
    assert len(greedy) == 1


def _policy(tiny_dir: Path, tmp_path: Path):
    sft_dir = tmp_path / "sft"
    _sft(tiny_dir, sft_dir)
    tokenizer = load_tokenizer(str(tiny_dir))
    base = load_base_model(str(tiny_dir), quantize=False)
    return load_policy_with_ref(base, sft_dir / "adapter"), tokenizer


def test_run_dpo_and_resume(tiny_dir: Path, tmp_path: Path) -> None:
    model, tokenizer = _policy(tiny_dir, tmp_path)
    triples = [(t, t, t[::-1]) for t in TEXTS * 2]
    settings = DPOSettings(lr=5e-3, batch_size=4, micro_batch_size=2,
                           max_length=96, max_prompt_tokens=48,
                           alpha=0.05, save_every_steps=1)
    out = tmp_path / "dpo"
    summary = run_dpo(model, tokenizer, triples, settings, out, "d",
                      log=lambda *_: None)
    assert summary["method"] == "R-DPO"
    assert summary["steps"] == 2
    assert (out / "adapter" / "adapter_config.json").exists()
    again = run_dpo(model, tokenizer, triples, settings, out, "d",
                    log=lambda *_: None)
    assert again == summary
    for name, param in model.named_parameters():
        if ".ref." in name and "lora_" in name:
            assert not param.requires_grad
    assert any(p.requires_grad for n, p in model.named_parameters() if ".default." in n)


def test_run_grpo(tiny_dir: Path, tmp_path: Path) -> None:
    model, tokenizer = _policy(tiny_dir, tmp_path)
    settings = GRPOSettings(
        num_generations=2, lr=1e-3, max_completion_length=6,
        prompts_per_step=2, micro_batch_size=2, max_prompt_tokens=48,
        save_every_steps=1,
    )

    def reward(prompts: list[str], completions: list[str]) -> list[float]:
        return [float(len(c)) for c in completions]

    out = tmp_path / "grpo"
    summary = run_grpo(model, tokenizer, TEXTS, reward, settings, out, "g",
                       log=lambda *_: None)
    assert summary["steps"] == 2
    assert (out / "adapter" / "adapter_config.json").exists()
