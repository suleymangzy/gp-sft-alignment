import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.feature_extraction import (
    FEATURE_NAMES,
    apply_normalization,
    build_feature_frame,
    clip_and_normalize,
    response_token_stats,
    type_token_ratio,
)


def _frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.lognormal(size=(n, len(FEATURE_NAMES)))
    data[0] = 1e6  # outlier that must be clipped
    return pd.DataFrame(data, columns=list(FEATURE_NAMES))


def test_clip_and_normalize_range_and_outliers():
    frame = _frame()
    normalized, stats = clip_and_normalize(frame, (1, 99))
    assert list(normalized.columns) == list(FEATURE_NAMES)
    assert normalized.to_numpy().min() == 0.0
    assert normalized.to_numpy().max() == 1.0
    assert (normalized.iloc[0] == 1.0).all()  # outlier clipped to the top
    for name in FEATURE_NAMES:
        assert stats[name]["clip_high"] < 1e6


def test_apply_normalization_matches_fit():
    frame = _frame()
    normalized, stats = clip_and_normalize(frame)
    again = apply_normalization(frame.to_numpy(), stats)
    np.testing.assert_allclose(again, normalized.to_numpy())


def test_constant_and_nonfinite_columns():
    frame = _frame()
    frame["L_x"] = 5.0
    frame.loc[3, "PPL"] = np.inf
    with pytest.warns(UserWarning, match="Non-finite"):
        normalized, _ = clip_and_normalize(frame)
    assert (normalized["L_x"] == 0.0).all()
    assert np.isfinite(normalized.to_numpy()).all()


def test_unsupported_normalization_rejected():
    with pytest.raises(ValueError):
        clip_and_normalize(_frame(), normalization="zscore")


def test_type_token_ratio():
    assert type_token_ratio([1, 1, 2, 2]) == 0.5
    assert type_token_ratio([]) == 0.0


def test_build_feature_frame_computes_d_div():
    raw = pd.DataFrame(
        {"L_x": [3], "L_y": [4], "PPL": [2.0], "IFD": [0.5], "H_y": [1.0], "TTR": [0.5]}
    )
    frame = build_feature_frame(raw, np.array([0.4]))
    assert list(frame.columns) == list(FEATURE_NAMES)
    assert frame["D_div"].iloc[0] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        build_feature_frame(raw, np.array([0.1, 0.2]))


def test_response_token_stats_uniform_logits():
    torch = pytest.importorskip("torch")
    vocab = 8
    ce, entropy = response_token_stats(torch.zeros(5, vocab), torch.zeros(5, dtype=torch.long))
    expected = float(np.log(vocab))
    assert torch.allclose(ce, torch.full((5,), expected), atol=1e-5)
    assert torch.allclose(entropy, torch.full((5,), expected), atol=1e-5)


def test_response_token_stats_confident_prediction():
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[20.0, 0.0, 0.0]])
    ce, entropy = response_token_stats(logits, torch.tensor([0]))
    assert ce.item() < 1e-6 and entropy.item() < 1e-6


def test_extractor_indexing_against_bigram_reference():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from src.preprocessing.feature_extraction import FeatureExtractor

    vocab = 10
    table = torch.randn(vocab, vocab, generator=torch.Generator().manual_seed(0))

    def fake_tokenizer(text, add_special_tokens=False):
        return {"input_ids": [ord(c) % vocab for c in text]}

    extractor = object.__new__(FeatureExtractor)
    extractor.device = torch.device("cpu")
    extractor.tokenizer = fake_tokenizer
    extractor.model = lambda input_ids, attention_mask: SimpleNamespace(
        logits=table[input_ids]
    )
    extractor.sep_id, extractor.pad_id = 9, 0
    extractor.batch_size = 2
    extractor.max_prompt_tokens, extractor.max_response_tokens = 4, 5
    extractor._header = fake_tokenizer("H")["input_ids"]
    extractor._footer = fake_tokenizer("F")["input_ids"]

    prompts = ["abcdefgh", "xy", "klm"]
    responses = ["pqrstuvw", "zz", "abc"]
    result = extractor.extract(prompts, responses, show_progress=False)

    def reference(prompt: str, response: str) -> list[float]:
        body = fake_tokenizer(prompt)["input_ids"]
        y_full = fake_tokenizer(response)["input_ids"]
        y = y_full[:5]
        ctx = extractor._header + body[:4] + extractor._footer
        def stats(prev_tokens):
            logp = torch.log_softmax(table[prev_tokens], dim=-1)
            ce = -logp[torch.arange(len(y)), y]
            ent = -(logp.exp() * logp).sum(-1)
            return ce.mean().item(), ent.mean().item()
        cond, entropy = stats([ctx[-1], *y[:-1]])
        uncond, _ = stats([9, *y[:-1]])
        return [len(body), len(y_full), float(np.exp(cond)), cond / uncond, entropy,
                len(set(y)) / len(y)]

    for row, (p, r) in enumerate(zip(prompts, responses)):
        np.testing.assert_allclose(result.iloc[row].to_numpy(), reference(p, r), rtol=1e-4)

    ckpt = Path(tempfile.mkdtemp()) / "part.npz"
    first = extractor.extract(prompts, responses, show_progress=False, checkpoint=ckpt, save_every=1)
    assert ckpt.exists()
    extractor.model = None  # a resumed run must not touch the model
    again = extractor.extract(prompts, responses, show_progress=False, checkpoint=ckpt)
    np.testing.assert_allclose(first.to_numpy(), again.to_numpy())
