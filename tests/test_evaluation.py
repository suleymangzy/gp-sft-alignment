"""Tests for evaluation metrics, judge and notebooks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.generation import backbone_of
from src.evaluation.llm_judge import (
    LocalPrometheusJudge,
    PairwiseJudge,
    compare_models,
    length_controlled_win_rate,
    parse_prometheus_verdict,
    parse_verdict,
    run_all_comparisons,
)
from src.evaluation.metrics import ResourceTracker, mean_response_length, token_level_kl
from src.training.common import aligned_model_name
from src.training.sft_trainer import select_variant_ids


class FakeClient:
    """Judge that always prefers the longer answer (position independent)."""

    def __init__(self, bias_a: bool = False) -> None:
        self.calls = 0
        self.bias_a = bias_a

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        if self.bias_a:
            return "position bias [[A]]"
        a = user.split("[The Start of Assistant A's Answer]\n")[1].split("\n[The End")[0]
        b = user.split("[The Start of Assistant B's Answer]\n")[1].split("\n[The End")[0]
        return "ok [[A]]" if len(a) > len(b) else "ok [[B]]"


def test_parse_verdict() -> None:
    assert parse_verdict("x [[A]] then [[B]]") == "B"
    assert parse_verdict("nothing") == "C"


def test_judge_position_swap_and_cache(tmp_path: Path) -> None:
    client = FakeClient()
    judge = PairwiseJudge(client, tmp_path / "cache.jsonl", max_workers=2)
    assert judge.judge_pair("q", "long answer", "s")["score_a"] == 1.0
    assert judge.judge_pair("q", "s", "long answer")["score_a"] == 0.0
    calls = client.calls
    judge2 = PairwiseJudge(client, tmp_path / "cache.jsonl")
    judge2.judge_pair("q", "long answer", "s")
    assert client.calls == calls  # served from cache
    biased = PairwiseJudge(FakeClient(bias_a=True))
    assert biased.judge_pair("q", "x", "y")["score_a"] == 0.5


@pytest.mark.parametrize(
    ("output", "expected"),
    [("Feedback [RESULT] A", "A"), ("Feedback [RESULT] B", "B"),
     ("No valid decision", "tie")],
)
def test_prometheus_verdict_with_mock_generate(output: str, expected: str) -> None:
    client = LocalPrometheusJudge(generate=lambda _: output)
    if expected == "tie":
        with pytest.warns(UserWarning, match="no valid"):
            verdict = client.complete_pair("question", "answer one", "answer two")
    else:
        verdict = client.complete_pair("question", "answer one", "answer two")
    assert parse_prometheus_verdict(output) == expected
    assert parse_verdict(verdict) == ("C" if expected == "tie" else expected)


def test_prometheus_position_swap_and_cache(tmp_path: Path) -> None:
    prompts = []

    def generate(prompt: str) -> str:
        prompts.append(prompt)
        if "###Response A:\nlong answer\n" in prompt:
            return "Feedback: better. [RESULT] A"
        return "Feedback: better. [RESULT] B"

    client = LocalPrometheusJudge(generate=generate)
    cache = tmp_path / "prometheus.jsonl"
    judge = PairwiseJudge(client, cache)
    assert judge.judge_pair("question", "long answer", "short") == {
        "verdict_ab": "A", "verdict_ba": "B", "score_a": 1.0,
    }
    assert len(prompts) == 2
    assert "###Response B:\nlong answer\n" in prompts[1]
    assert "###Reference Answer:" in prompts[0]
    assert "###Score Rubric:" in prompts[0]
    assert PairwiseJudge(client, cache).judge_pair("question", "long answer", "short")[
        "score_a"
    ] == 1.0
    assert len(prompts) == 2


def test_judge_many_reports_progress() -> None:
    messages = []
    judge = PairwiseJudge(FakeClient(), max_workers=1, log=messages.append)
    results = judge.judge_many([("q", "long", "s")] * 11)
    assert len(results) == 11
    assert messages == ["  Hakem: 10/11", "  Hakem: 11/11"]


def test_run_all_comparisons_uses_configured_local_pairs(tmp_path: Path) -> None:
    class Config:
        tables_dir = tmp_path

        def section(self, name: str) -> dict:
            assert name == "evaluation"
            return {
                "judge": {"backend": "prometheus_local", "pairs": [["A", "B"]]},
                "judge_max_workers": 2,
            }

    client = LocalPrometheusJudge(generate=lambda _: "[RESULT] A")
    rows = [{"id": "1", "prompt": "q", "response": "a", "n_tokens": 1}]
    result = run_all_comparisons(
        Config(), client=client, load_fn=lambda *_: rows, log=lambda *_: None,
    )
    assert len(result) == 2
    assert set(result["model_a"]) == {"A"}
    assert set(result["model_b"]) == {"B"}
    assert list(tmp_path.glob("judge_cache_prometheus_*.jsonl"))
    assert not (tmp_path / "judge_cache.jsonl").exists()


def test_lc_win_rate_removes_length_effect() -> None:
    rng = np.random.default_rng(0)
    d = rng.normal(0, 50, 400)
    wins = (rng.random(400) < 1 / (1 + np.exp(-d / 25))).astype(float)
    raw = wins.mean() * 100
    lc = length_controlled_win_rate(wins, d)
    assert abs(lc - 50) < abs(raw - 50) + 8
    assert 35 < lc < 65
    assert length_controlled_win_rate([1, 1, 1, 1], [1, 2, 3, 4]) == 100.0


def test_compare_models() -> None:
    gens_a = [{"id": str(i), "prompt": "p", "response": "long" * 5, "n_tokens": 20} for i in range(6)]
    gens_b = [{"id": str(i), "prompt": "p", "response": "s", "n_tokens": 1} for i in range(6)]
    summary, frame = compare_models(PairwiseJudge(FakeClient()), "A", "B", gens_a, gens_b, "x")
    assert summary["win_rate"] == 100.0 and len(frame) == 6


def test_metrics_helpers() -> None:
    assert mean_response_length([2, 4])["mean"] == 3.0
    with ResourceTracker() as tracker:
        pass
    assert tracker.report()["seconds"] >= 0


def test_token_level_kl_matches_full_vocabulary_calculation() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)
    p = torch.randn(2, 7, 23)
    q = torch.randn(2, 7, 23)
    mask = torch.tensor([[0, 0, 1, 1, 1, 0, 0], [0, 1, 1, 1, 1, 1, 0]])
    logp, logq = p.log_softmax(-1), q.log_softmax(-1)
    expected = (logp.exp() * (logp - logq)).sum(-1) * mask
    actual = token_level_kl(p, q, mask, chunk_size=3)
    torch.testing.assert_close(actual["per_token"], expected)
    assert actual["n_tokens"] == int(mask.sum())
    assert actual["kl_mean"] == pytest.approx(float(expected.sum() / mask.sum()))
    with pytest.raises(ValueError):
        token_level_kl(p, q, mask, chunk_size=0)


def test_names() -> None:
    assert aligned_model_name("GP-Strat1k", "rdpo") == "Model_GP-RDPO"
    assert backbone_of("Model_IFD-GRPO") == "IFD1k"
    assert backbone_of("Model_SFT-IFD1k") is None


def test_select_variant_ids(tmp_path: Path) -> None:
    pool = pd.DataFrame({"id": [f"s:{i}" for i in range(20)]})
    feats = pd.DataFrame({"id": pool["id"], "IFD": np.arange(20.0)})
    ifd = select_variant_ids("IFD1k", pool, feats, tmp_path, subset_size=3)
    assert ifd == ["s:19", "s:18", "s:17"]
    assert len(select_variant_ids("Rand1k", pool, None, tmp_path, subset_size=5)) == 5
    pd.DataFrame({"id": ["s:1", "s:2"]}).to_parquet(tmp_path / "d_gp_1k.parquet")
    assert select_variant_ids("GP-Strat1k", pool, None, tmp_path) == ["s:1", "s:2"]
    with pytest.raises(ValueError):
        select_variant_ids("nope", pool, None, tmp_path)


def test_notebooks_valid() -> None:
    nbformat = pytest.importorskip("nbformat")
    files = sorted(Path("notebooks").glob("0*.ipynb"))
    assert len(files) == 6
    for file in files:
        nb = nbformat.read(file, as_version=4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(file), "exec")
        assert json.loads(file.read_text(encoding="utf-8"))["metadata"]["accelerator"] == "GPU"
