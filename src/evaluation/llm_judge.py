"""GPT-4o blind pairwise judging with position swap and Length-Controlled Win-Rate.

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
        self, client: ChatClient, cache_path: str | Path | None = None,
        max_workers: int = 8,
    ) -> None:
        """``cache_path`` stores raw verdicts so that reruns are free."""
        self.client = client
        self.cache_path = Path(cache_path) if cache_path else None
        self.max_workers = max_workers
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
            return list(pool.map(lambda t: self.judge_pair(*t), items))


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
    client: ChatClient | None = None,
    load_fn: Callable[[Any, str, str], list[dict[str, Any]]] | None = None,
    log: Any = print,
) -> pd.DataFrame:
    """Run every ``evaluation.comparisons`` pair on both prompt sets.

    Saves ``outputs/tables/judge_results.{csv,json}`` and per-prompt verdicts to
    ``judge_per_prompt.csv``. Pairs lacking generations are skipped.
    """
    from src.evaluation.generation import PROMPT_SETS, load_generations

    ev = config.section("evaluation")
    client = client or OpenAIChatClient(ev["judge_model"], float(ev["judge_temperature"]))
    load_fn = load_fn or load_generations
    judge = PairwiseJudge(
        client, config.tables_dir / "judge_cache.jsonl", int(ev["judge_max_workers"])
    )
    summaries, frames = [], []
    for name_a, name_b in ev["comparisons"]:
        for prompt_set in PROMPT_SETS:
            ga, gb = load_fn(config, name_a, prompt_set), load_fn(config, name_b, prompt_set)
            if not ga or not gb:
                log(f"atlandı (üretim yok): {name_a} vs {name_b} [{prompt_set}]")
                continue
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
