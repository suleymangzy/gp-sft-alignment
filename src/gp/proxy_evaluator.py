"""Multi-fidelity proxy evaluation of GP candidates with micro-SFT.

The proxy model (Qwen2.5-0.5B) is loaded to the GPU **once**. For every
candidate the LoRA adapters are re-initialised with a fixed seed
(:meth:`LoraMicroSFT.reset_lora_parameters`) so that differences in validation
loss come only from the selected training data, never from the initialisation.

Two stages:

* **Stage A** – quick screening (``stage1_steps`` ~ 15-20 steps) scored on a
  50-sample stratified validation subset (single mean loss).
* **Stage B** – the top ``keep_ratio`` of candidates are re-trained for
  ``stage2_steps`` (~60) and scored on D_val-250, yielding a loss vector
  ``L_j = [L_j,1 ... L_j,10]`` (one mean loss per task category).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from src.preprocessing.feature_extraction import PROMPT_FOOTER, PROMPT_HEADER

Pair = tuple[str, str]  # (prompt, response)
STAGE_A, STAGE_B = "A", "B"


@dataclass
class ValidationSet:
    """Validation prompts/responses with one task category per example."""

    pairs: list[Pair]
    categories: list[str]
    category_names: list[str] = field(init=False)

    def __post_init__(self) -> None:
        """Fix a deterministic (sorted) category order."""
        if len(self.pairs) != len(self.categories):
            raise ValueError("pairs and categories must have equal length")
        self.category_names = sorted(set(self.categories))

    def category_means(self, losses: np.ndarray) -> list[float]:
        """Mean loss per category, in ``category_names`` order."""
        cats = np.asarray(self.categories)
        return [float(np.mean(losses[cats == name])) for name in self.category_names]


@dataclass
class CandidateResult:
    """Evaluation outcome of one candidate.

    Attributes:
        stage: ``"B"`` if fully evaluated, ``"A"`` if eliminated in screening.
        loss_a: Mean stage-A validation loss.
        category_losses: 10-dim loss vector (penalised for stage-A candidates).
    """

    stage: str
    loss_a: float
    category_losses: list[float]

    @property
    def mean_loss(self) -> float:
        """Mean over category losses."""
        return float(np.mean(self.category_losses))

    def to_flat(self) -> dict[str, float]:
        """Flat float dict (``FitnessCache`` format)."""
        flat = {"loss_a": self.loss_a, "stage_b": float(self.stage == STAGE_B)}
        flat.update({f"cat_{i}": v for i, v in enumerate(self.category_losses)})
        return flat

    @classmethod
    def from_flat(cls, flat: dict[str, float]) -> CandidateResult:
        """Inverse of :meth:`to_flat`."""
        n = sum(1 for k in flat if k.startswith("cat_"))
        return cls(
            stage=STAGE_B if flat.get("stage_b", 0.0) >= 0.5 else STAGE_A,
            loss_a=float(flat["loss_a"]),
            category_losses=[float(flat[f"cat_{i}"]) for i in range(n)],
        )


class MicroSFTBackend(Protocol):
    """Anything that can train from scratch and score examples."""

    def fit(self, pairs: Sequence[Pair], steps: int, seed: int) -> None:
        """Reset the adapter with ``seed`` and train ``steps`` steps."""

    def score(self, pairs: Sequence[Pair]) -> np.ndarray:
        """Per-example mean response-token cross-entropy."""


class ProxyEvaluator:
    """Two-stage multi-fidelity evaluator.

    Args:
        backend: Micro-SFT backend (e.g. :class:`LoraMicroSFT`).
        pool_pairs: ``(prompt, response)`` for every pool sample; candidate
            selections are indices into this sequence.
        val_stage_a: Small stratified validation subset (50 samples).
        val_stage_b: D_val-250 with 10 task categories.
        stage1_steps: Stage-A steps.
        stage2_steps: Stage-B steps.
        keep_ratio: Fraction of candidates promoted to stage B.
        seed: Fixed LoRA-reset / data-order seed.
    """

    def __init__(
        self,
        backend: MicroSFTBackend,
        pool_pairs: Sequence[Pair],
        val_stage_a: ValidationSet,
        val_stage_b: ValidationSet,
        stage1_steps: int = 20,
        stage2_steps: int = 60,
        keep_ratio: float = 0.5,
        seed: int = 42,
    ) -> None:
        """Store the backend, data and fidelity schedule."""
        self.backend = backend
        self.pool_pairs = pool_pairs
        self.val_a = val_stage_a
        self.val_b = val_stage_b
        self.stage1_steps = stage1_steps
        self.stage2_steps = stage2_steps
        self.keep_ratio = keep_ratio
        self.seed = seed

    def _train_pairs(self, selection: Sequence[int]) -> list[Pair]:
        return [self.pool_pairs[i] for i in selection]

    def stage_a(self, selection: Sequence[int]) -> float:
        """Fast screening: mean validation loss on the 50-sample subset."""
        self.backend.fit(self._train_pairs(selection), self.stage1_steps, self.seed)
        return float(np.mean(self.backend.score(self.val_a.pairs)))

    def stage_b(self, selection: Sequence[int]) -> list[float]:
        """Full micro-SFT; per-category loss vector on D_val-250."""
        self.backend.fit(self._train_pairs(selection), self.stage2_steps, self.seed)
        return self.val_b.category_means(self.backend.score(self.val_b.pairs))

    def evaluate_population(
        self, selections: Sequence[Sequence[int]]
    ) -> list[CandidateResult]:
        """Evaluate candidates with stage-A screening and stage-B refinement.

        Eliminated candidates receive the element-wise worst (max) loss vector
        of the promoted ones, so lexicase never prefers an un-refined tree.
        """
        n = len(selections)
        if n == 0:
            return []
        t0 = time.time()
        losses_a = []
        for i, sel in enumerate(selections):
            losses_a.append(self.stage_a(sel))
            print(f"[proxy] stage A {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
        n_keep = min(n, max(1, math.ceil(self.keep_ratio * n)))
        promoted = sorted(range(n), key=lambda i: (losses_a[i], i))[:n_keep]

        vectors: dict[int, list[float]] = {}
        for k, i in enumerate(promoted):
            vectors[i] = self.stage_b(selections[i])
            print(f"[proxy] stage B {k + 1}/{n_keep} ({time.time() - t0:.0f}s)", flush=True)
        penalty = np.max(np.array(list(vectors.values())), axis=0).tolist()
        return [
            CandidateResult(STAGE_B, losses_a[i], vectors[i])
            if i in vectors
            else CandidateResult(STAGE_A, losses_a[i], list(penalty))
            for i in range(n)
        ]


class LoraMicroSFT:
    """LoRA micro-SFT backend on a (peft-wrapped) causal LM.

    The base model stays frozen on the GPU; only LoRA parameters are reset and
    trained for every candidate. Loss is computed on response tokens (+EOS).

    Args:
        model: A ``peft`` model with LoRA layers.
        tokenizer: Matching tokenizer.
        lr: AdamW learning rate.
        batch_size: Effective batch size per optimizer step.
        micro_batch_size: Per-forward batch size (gradient accumulation).
        max_length: Max total tokens per example.
        max_prompt_tokens: Max prompt tokens (prompt head is kept).
        warmup_steps: Linear LR warm-up steps.
        device: Torch device (defaults to the model's device).
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        lr: float = 2e-4,
        batch_size: int = 16,
        micro_batch_size: int = 4,
        max_length: int = 384,
        max_prompt_tokens: int = 192,
        warmup_steps: int = 3,
        device: str | None = None,
    ) -> None:
        """Keep references and cast trainable (LoRA) weights to fp32."""
        import torch

        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.lr = lr
        self.batch_size = batch_size
        self.micro_batch_size = micro_batch_size
        self.max_length = max_length
        self.max_prompt_tokens = max_prompt_tokens
        self.warmup_steps = warmup_steps
        self.device = device or str(next(model.parameters()).device)
        self._cache: dict[Pair, tuple[np.ndarray, int]] = {}
        for param in self.lora_parameters():
            param.data = param.data.float()

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        gp_cfg: dict[str, Any],
        device: str | None = None,
    ) -> LoraMicroSFT:
        """Load the base model once and attach LoRA adapters (config ``gp``)."""
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        use_cuda = torch.cuda.is_available()
        device = device or ("cuda" if use_cuda else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16 if use_cuda else torch.float32
        ).to(device)
        default_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
        lora = LoraConfig(
            r=int(gp_cfg.get("lora_r", 8)),
            lora_alpha=int(gp_cfg.get("lora_alpha", 16)),
            lora_dropout=float(gp_cfg.get("lora_dropout", 0.0)),
            target_modules=list(gp_cfg.get("lora_target_modules", default_targets)),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora)
        return cls(
            model,
            tokenizer,
            lr=float(gp_cfg.get("proxy_lr", 2e-4)),
            batch_size=int(gp_cfg.get("proxy_batch_size", 16)),
            micro_batch_size=int(gp_cfg.get("proxy_micro_batch_size", 4)),
            max_length=int(gp_cfg.get("proxy_max_length", 384)),
            max_prompt_tokens=int(gp_cfg.get("proxy_max_prompt_tokens", 192)),
            device=device,
        )

    def lora_parameters(self) -> list[Any]:
        """All trainable LoRA parameters."""
        return [p for n, p in self.model.named_parameters() if "lora_" in n]

    def reset_lora_parameters(self, seed: int) -> None:
        """Re-initialise every LoRA layer deterministically.

        ``A`` ~ Kaiming-uniform(a=sqrt(5)), ``B`` = 0 (so the adapter starts
        as an exact no-op), after ``torch.manual_seed(seed)``.
        """
        torch = self.torch
        torch.manual_seed(seed)
        for module in self.model.modules():
            lora_a = getattr(module, "lora_A", None)
            lora_b = getattr(module, "lora_B", None)
            if not lora_a or not lora_b:
                continue
            for name in list(lora_a.keys()):
                torch.nn.init.kaiming_uniform_(lora_a[name].weight, a=math.sqrt(5))
                torch.nn.init.zeros_(lora_b[name].weight)

    def _encode(self, pair: Pair) -> tuple[np.ndarray, int]:
        """Token ids and prompt length (labels are masked before it)."""
        if pair in self._cache:
            return self._cache[pair]
        tok = self.tokenizer
        prompt_ids = tok(
            PROMPT_HEADER + pair[0] + PROMPT_FOOTER, add_special_tokens=False
        )["input_ids"][: self.max_prompt_tokens]
        resp_ids = tok(pair[1], add_special_tokens=False)["input_ids"]
        resp_ids = resp_ids[: self.max_length - len(prompt_ids) - 1]
        resp_ids = resp_ids + [tok.eos_token_id]
        encoded = (
            np.array(prompt_ids + resp_ids, dtype=np.int32),
            len(prompt_ids),
        )
        self._cache[pair] = encoded
        return encoded

    def _batch(self, pairs: Sequence[Pair]) -> tuple[Any, Any, Any]:
        """Right-padded ``input_ids``, ``attention_mask``, ``labels``."""
        torch = self.torch
        encoded = [self._encode(p) for p in pairs]
        width = max(len(ids) for ids, _ in encoded)
        pad = self.tokenizer.pad_token_id
        ids = np.full((len(encoded), width), pad, dtype=np.int64)
        mask = np.zeros((len(encoded), width), dtype=np.int64)
        labels = np.full((len(encoded), width), -100, dtype=np.int64)
        for row, (seq, n_prompt) in enumerate(encoded):
            ids[row, : len(seq)] = seq
            mask[row, : len(seq)] = 1
            labels[row, n_prompt : len(seq)] = seq[n_prompt:]
        to = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        return to(ids), to(mask), to(labels)

    def _token_losses(self, pairs: Sequence[Pair]) -> tuple[Any, Any]:
        """Per-example summed CE and response-token counts for a micro-batch."""
        torch = self.torch
        ids, mask, labels = self._batch(pairs)
        logits = self.model(input_ids=ids, attention_mask=mask).logits
        logits = logits[:, :-1].float()
        target = labels[:, 1:]
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(target.shape)
        valid = (target != -100).float()
        return (ce * valid).sum(dim=1), valid.sum(dim=1)

    def fit(self, pairs: Sequence[Pair], steps: int, seed: int) -> None:
        """Reset LoRA with ``seed`` and train ``steps`` optimizer steps."""
        torch = self.torch
        self.reset_lora_parameters(seed)
        self.model.train()
        params = self.lora_parameters()
        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=0.0)
        rng = np.random.default_rng(seed)
        order: list[int] = []
        for step in range(steps):
            while len(order) < self.batch_size:
                order.extend(rng.permutation(len(pairs)).tolist())
            batch = [pairs[i] for i in order[: self.batch_size]]
            del order[: self.batch_size]
            for group in optimizer.param_groups:
                group["lr"] = self.lr * min(
                    1.0, (step + 1) / max(1, self.warmup_steps)
                )
            optimizer.zero_grad(set_to_none=True)
            total_tokens = 0
            for p in batch:
                seq, n_prompt = self._encode(p)
                total_tokens += len(seq) - n_prompt
            for start in range(0, len(batch), self.micro_batch_size):
                chunk = batch[start : start + self.micro_batch_size]
                loss_sum, _ = self._token_losses(chunk)
                (loss_sum.sum() / total_tokens).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        self.model.eval()

    def score(self, pairs: Sequence[Pair]) -> np.ndarray:
        """Per-example mean response-token cross-entropy (no gradients)."""
        torch = self.torch
        self.model.eval()
        out: list[float] = []
        with torch.no_grad():
            for start in range(0, len(pairs), 8):
                loss_sum, count = self._token_losses(pairs[start : start + 8])
                out.extend((loss_sum / count.clamp(min=1)).cpu().tolist())
        return np.asarray(out, dtype=np.float64)
