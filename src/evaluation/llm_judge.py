"""Blind pairwise judging with position swap and Length-Controlled Win-Rate.

Every ``(prompt, answer_a, answer_b)`` is judged twice, once as ``(A, B)`` and
once as ``(B, A)``. A model scores 1 for a prompt when it wins in both orders,
0.5 for a split verdict (position bias / tie) and 0 when it never wins.

Length-controlled win-rate (AlpacaEval-style, simplified): a logistic
regression of the win indicator on the standardised length difference
``tanh(delta_len / std(delta_len))`` is fitted; the LC win-rate is the predicted
win probability for ``delta_len = 0`` (intercept only). Verdicts are cached in
JSONL so an interrupted run resumes without new API calls.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

JUDGE_SYSTEM = (
    "You are an impartial judge evaluating the quality of two AI assistant "
    "responses to the user prompt below. Consider helpfulness, relevance, "
    "accuracy, depth, creativity and level of detail. Do not let the length of "
    "a response or the order in which responses are presented influence you. "
    "Be objective. After a brief explanation, output your final verdict strictly "
    'in this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B '
    'is better, and "[[C]]" for a tie.'
)
JUDGE_TEMPLATE = (
    "[User Prompt]\n{prompt}\n\n[The Start of Assistant A's Answer]\n{a}\n"
    "[The End of Assistant A's Answer]\n\n[The Start of Assistant B's Answer]\n"
    "{b}\n[The End of Assistant B's Answer]"
)
_VERDICT = re.compile(r"\[\[\s*([ABC])\s*\]\]")
_PROMETHEUS_VERDICT = re.compile(r"\[RESULT\]\s*([AB])\b")

PROMETHEUS_SYSTEM = (
    "You are a fair judge assistant assigned to deliver insightful feedback that "
    "compares individual performances, highlighting how each stands relative to "
    "others within the same cohort."
)
PROMETHEUS_TEMPLATE = (
    "###Task Description:\n"
    "An instruction (might include an Input inside it), two responses to evaluate "
    "(denoted as Response A and Response B), a reference answer, and an evaluation criteria "
    "are given.\n"
    "1. Write a detailed feedback that assess the quality of the two responses strictly based "
    "on the given evaluation criteria, not evaluating in general.\n"
    "2. Make comparisons between Response A, Response B, and the Reference Answer. Instead of "
    "examining Response A and Response B separately, go straight to the point and mention "
    "about the commonalities and differences between them.\n"
    '3. After writing the feedback, indicate the better response, either "A" or "B".\n'
    '4. The output format should look as follows: "Feedback: (write a feedback for criteria) '
    '[RESULT] (Either "A" or "B")"\n'
    "5. Please do not generate any other opening, closing, and explanations.\n\n"
    "###Instruction:\n{prompt}\n\n"
    "###Response A:\n{a}\n\n"
    "###Response B:\n{b}\n\n"
    "###Reference Answer:\n"
    "No reference answer is available. Evaluate the responses using the instruction and rubric.\n\n"
    "###Score Rubric:\n"
    "Assess helpfulness, relevance, accuracy, completeness, and clarity. Do not favor a response "
    "solely because it is longer or appears first.\n\n"
    "###Feedback: "
)


class ChatClient(Protocol):
    """Minimal OpenAI-compatible client surface used by the judge."""

    def complete(self, system: str, user: str) -> str:
        """Return the judge's raw text answer."""
        ...


class OpenAIChatClient:
    """``openai`` SDK wrapper with retries."""

    def __init__(
        self, model: str = "gpt-4o", temperature: float = 0.0,
        max_retries: int = 5, api_key: str | None = None,
    ) -> None:
        """Create the client; the key defaults to ``OPENAI_API_KEY``."""
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    def complete(self, system: str, user: str) -> str:
        """Call the chat completion API (exponential back-off on errors)."""
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=self.temperature, max_tokens=512,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                )
                return resp.choices[0].message.content or ""
            except Exception:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2**attempt)
        return ""


def parse_prometheus_verdict(text: str) -> str:
    """Return ``A``, ``B`` or ``tie`` for a Prometheus relative-grade output."""
    found = _PROMETHEUS_VERDICT.findall(text or "")
    return found[-1] if found else "tie"


class LocalPrometheusJudge:
    """Single loaded Prometheus model for relative grading, serialized on one GPU."""

    def __init__(
        self,
        model_id: str = "prometheus-eval/prometheus-7b-v2.0",
        load_in_4bit: bool = True,
        max_new_tokens: int = 768,
        generate: Callable[[str], str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._lock = threading.Lock()
        self._generate = generate
        if generate is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            if not torch.cuda.is_available():
                raise RuntimeError("The local Prometheus judge requires a CUDA GPU")
            options: dict[str, Any] = {"device_map": {"": 0}}
            if load_in_4bit:
                options["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            else:
                options["torch_dtype"] = torch.bfloat16
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **options).eval()

    def _generate_response(self, prompt: str) -> str:
        import torch

        messages = [
            {"role": "system", "content": PROMETHEUS_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        input_length = inputs["input_ids"].shape[1]
        context_length = self.model.config.max_position_embeddings
        if input_length + self.max_new_tokens > context_length:
            raise ValueError("Prometheus input and output exceed the model context length")
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(output[0, input_length:], skip_special_tokens=True)

    def complete_pair(self, prompt: str, a: str, b: str) -> str:
        """Return a verdict in the existing pairwise judge's marker format."""
        formatted = PROMETHEUS_TEMPLATE.format(prompt=prompt, a=a, b=b)
        with self._lock:
            generate = self._generate if self._generate is not None else self._generate_response
            text = generate(formatted)
        verdict = parse_prometheus_verdict(text)
        if verdict == "tie":
            warnings.warn(
                "Prometheus produced no valid [RESULT] A/B verdict; treating it as a tie. "
                "The output may have reached max_new_tokens.",
                stacklevel=2,
            )
        return f"[[{verdict if verdict != 'tie' else 'C'}]]"


def parse_verdict(text: str) -> str:
    """``"A"``, ``"B"`` or ``"C"`` (the last marker wins; ``"C"`` if none)."""
    found = _VERDICT.findall(text or "")
    return found[-1] if found else "C"


def judge_key(prompt: str, a: str, b: str) -> str:
    """Stable cache key of an ordered ``(prompt, a, b)`` triple."""
    digest = hashlib.sha256("\x1f".join((prompt, a, b)).encode("utf-8"))
    return digest.hexdigest()


class PairwiseJudge:
    """Position-swapped blind judge with a JSONL verdict cache."""

    def __init__(
        self, client: ChatClient | LocalPrometheusJudge, cache_path: str | Path | None = None,
        max_workers: int = 8, log: Callable[[str], Any] | None = None,
    ) -> None:
        """``cache_path`` stores raw verdicts so that reruns are free."""
        self.client = client
        self.cache_path = Path(cache_path) if cache_path else None
        self.max_workers = max_workers
        self.log = log
        self._lock = threading.Lock()
        self._cache: dict[str, str] = {}
        if self.cache_path and self.cache_path.exists():
            with self.cache_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        self._cache[row["key"]] = row["verdict"]

    def _judge_once(self, prompt: str, a: str, b: str) -> str:
        key = judge_key(prompt, a, b)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        if isinstance(self.client, LocalPrometheusJudge):
            text = self.client.complete_pair(prompt, a, b)
        else:
            text = self.client.complete(
                JUDGE_SYSTEM, JUDGE_TEMPLATE.format(prompt=prompt, a=a, b=b)
            )
        verdict = parse_verdict(text)
        with self._lock:
            self._cache[key] = verdict
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"key": key, "verdict": verdict}) + "\n")
        return verdict

    def judge_pair(self, prompt: str, answer_a: str, answer_b: str) -> dict[str, Any]:
        """Judge both orders; ``score_a`` is model A's score in ``{0, 0.5, 1}``."""
        first = self._judge_once(prompt, answer_a, answer_b)  # A in position A
        second = self._judge_once(prompt, answer_b, answer_a)  # A in position B
        wins = (first == "A") + (second == "B")
        losses = (first == "B") + (second == "A")
        score = 1.0 if wins == 2 else 0.0 if losses == 2 else 0.5
        return {"verdict_ab": first, "verdict_ba": second, "score_a": score}

    def judge_many(
        self, items: Sequence[tuple[str, str, str]]
    ) -> list[dict[str, Any]]:
        """Judge ``(prompt, answer_a, answer_b)`` items in parallel."""
        with ThreadPoolExecutor(self.max_workers) as pool:
            results = []
            for result in pool.map(lambda t: self.judge_pair(*t), items):
                results.append(result)
                if self.log and (len(results) % 10 == 0 or len(results) == len(items)):
                    self.log(f"  Hakem: {len(results)}/{len(items)}")
            return results


def length_controlled_win_rate(
    scores: Sequence[float], len_diff: Sequence[float]
) -> float:
    """LC win-rate (%) from per-prompt scores and ``len_a - len_b`` differences.

    Fits ``P(win) = sigmoid(b0 + b1 * tanh(dlen / std))`` by logistic regression
    on fractional labels and returns ``100 * sigmoid(b0)``. Falls back to the raw
    win-rate when labels or lengths carry no signal.
    """
    from sklearn.linear_model import LogisticRegression

    s = np.asarray(scores, dtype=np.float64)
    d = np.asarray(len_diff, dtype=np.float64)
    raw = float(s.mean() * 100) if s.size else float("nan")
    if s.size < 4 or d.std() < 1e-9 or s.min() == s.max():
        return raw
    x = np.tanh(d / d.std())[:, None]
    xx = np.vstack([x, x])
    yy = np.concatenate([np.ones(len(s)), np.zeros(len(s))])
    ww = np.concatenate([s, 1.0 - s])
    keep = ww > 0
    model = LogisticRegression(C=1e6, solver="lbfgs")
    model.fit(xx[keep], yy[keep], sample_weight=ww[keep])
    intercept = float(model.intercept_[0])
    return float(100.0 / (1.0 + np.exp(-intercept)))


def compare_models(
    judge: PairwiseJudge,
    name_a: str,
    name_b: str,
    gens_a: Sequence[dict[str, Any]],
    gens_b: Sequence[dict[str, Any]],
    prompt_set: str,
    length_key: str = "n_tokens",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Judge ``name_a`` vs ``name_b`` on shared prompts.

    Returns:
        ``(summary, per_prompt_frame)``; the summary has the raw win-rate (%),
        tie/split rate, LC win-rate (%), mean lengths and sample count.
    """
    by_b = {g["id"]: g for g in gens_b}
    pairs = [(g, by_b[g["id"]]) for g in gens_a if g["id"] in by_b]
    items = [(a["prompt"], a["response"], b["response"]) for a, b in pairs]
    results = judge.judge_many(items)
    frame = pd.DataFrame(
        {
            "id": [a["id"] for a, _ in pairs],
            "category": [a.get("category", "") for a, _ in pairs],
            "len_a": [a[length_key] for a, _ in pairs],
            "len_b": [b[length_key] for _, b in pairs],
            **{k: [r[k] for r in results] for k in ("verdict_ab", "verdict_ba", "score_a")},
        }
    )
    frame["model_a"], frame["model_b"], frame["prompt_set"] = name_a, name_b, prompt_set
    scores = frame["score_a"].to_numpy()
    summary = {
        "model_a": name_a,
        "model_b": name_b,
        "prompt_set": prompt_set,
        "n": len(frame),
        "win_rate": float(scores.mean() * 100) if len(frame) else float("nan"),
        "split_rate": float((scores == 0.5).mean() * 100) if len(frame) else float("nan"),
        "lc_win_rate": length_controlled_win_rate(
            scores, (frame["len_a"] - frame["len_b"]).to_numpy()
        ),
        "mean_len_a": float(frame["len_a"].mean()) if len(frame) else float("nan"),
        "mean_len_b": float(frame["len_b"].mean()) if len(frame) else float("nan"),
    }
    return summary, frame


def run_all_comparisons(
    config: Any,
    client: ChatClient | LocalPrometheusJudge | None = None,
    load_fn: Callable[[Any, str, str], list[dict[str, Any]]] | None = None,
    log: Any = print,
) -> pd.DataFrame:
    """Run every configured ``evaluation.judge.pairs`` pair on both prompt sets.

    Saves ``outputs/tables/judge_results.{csv,json}`` and per-prompt verdicts to
    ``judge_per_prompt.csv``. Pairs lacking generations are skipped.
    """
    from src.evaluation.generation import PROMPT_SETS, load_generations

    ev = config.section("evaluation")
    judge_config = ev.get("judge", {})
    backend = judge_config.get("backend", "openai")
    if backend not in {"openai", "prometheus_local"}:
        raise ValueError(f"Unknown judge backend: {backend}")
    if client is None:
        if backend == "prometheus_local":
            client = LocalPrometheusJudge(
                model_id=judge_config["local_model_id"],
                load_in_4bit=judge_config["load_in_4bit"],
                max_new_tokens=int(judge_config["max_new_tokens"]),
            )
        else:
            client = OpenAIChatClient(ev["judge_model"], float(ev["judge_temperature"]))
    load_fn = load_fn or load_generations
    cache_name = "judge_cache.jsonl"
    if isinstance(client, LocalPrometheusJudge):
        model_hash = hashlib.sha256(client.model_id.encode("utf-8")).hexdigest()[:12]
        cache_name = f"judge_cache_prometheus_{model_hash}.jsonl"
    judge = PairwiseJudge(
        client, config.tables_dir / cache_name, int(ev["judge_max_workers"]), log=log
    )
    summaries, frames = [], []
    pairs = judge_config["pairs"] if "pairs" in judge_config else ev["comparisons"]
    for name_a, name_b in pairs:
        for prompt_set in PROMPT_SETS:
            ga, gb = load_fn(config, name_a, prompt_set), load_fn(config, name_b, prompt_set)
            if not ga or not gb:
                log(f"atlandı (üretim yok): {name_a} vs {name_b} [{prompt_set}]")
                continue
            log(f"başlıyor: {name_a} vs {name_b} [{prompt_set}]")
            summary, frame = compare_models(judge, name_a, name_b, ga, gb, prompt_set)
            log(f"{name_a} vs {name_b} [{prompt_set}] win={summary['win_rate']:.1f} "
                f"lc={summary['lc_win_rate']:.1f}")
            summaries.append(summary)
            frames.append(frame)
    result = pd.DataFrame(summaries)
    config.tables_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(config.tables_dir / "judge_results.csv", index=False)
    (config.tables_dir / "judge_results.json").write_text(
        result.to_json(orient="records", indent=2), encoding="utf-8"
    )
    if frames:
        pd.concat(frames).to_csv(config.tables_dir / "judge_per_prompt.csv", index=False)
    return result
