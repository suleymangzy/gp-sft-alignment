import json
from pathlib import Path

import pytest

pytest.importorskip("datasets")
pytest.importorskip("pyarrow")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from datasets import Dataset, DatasetDict  # noqa: E402
from src.utils.data_loader import (  # noqa: E402
    build_candidate_pool,
    infer_split_name,
    load_dataset_splits,
    load_local_dataset,
    load_val_test_splits,
    messages_to_pair,
    stratified_val_test_split,
    to_prompt_response,
)


def _write_chat_parquet(path: Path, categories: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    messages = [
        [
            {"role": "user", "content": f"q{i}"},
            {"role": "assistant", "content": f"a{i}"},
        ]
        for i in range(len(categories))
    ]
    pq.write_table(pa.table({"messages": messages, "category": categories}), path)


def test_infer_split_name():
    assert infer_split_name(Path("train_sft-00000-of-00001.parquet")) == "train_sft"
    assert infer_split_name(Path("train-00000-of-00001-67c6c9fef07685a3.parquet")) == "train"
    assert infer_split_name(Path("test.jsonl")) == "test"
    assert infer_split_name(Path("alpaca_data_cleaned.json")) == "train"


def test_loads_parquet_splits_from_raw_dir(make_config, tmp_path):
    _write_chat_parquet(tmp_path / "raw" / "toy" / "data" / "train_sft-00000.parquet", ["a"] * 3)
    _write_chat_parquet(tmp_path / "raw" / "toy" / "data" / "test_sft-00000.parquet", ["b"] * 2)
    splits = load_dataset_splits("toy", make_config())
    assert set(splits) == {"train_sft", "test_sft"}
    assert len(load_local_dataset("toy", "train_sft", make_config())) == 3


def test_split_alias_resolution(make_config, tmp_path):
    _write_chat_parquet(tmp_path / "raw" / "toy" / "train-0.parquet", ["a"])
    assert len(load_local_dataset("toy", "train_sft", make_config())) == 1


def test_loads_json_and_jsonl_default_train(make_config, tmp_path):
    target = tmp_path / "raw" / "toy"
    target.mkdir(parents=True)
    rows = [{"instruction": "i", "input": "", "output": "o"}]
    (target / "data.json").write_text(json.dumps(rows), encoding="utf-8")
    ds = load_local_dataset("toy", "train", make_config())
    assert ds.column_names == ["instruction", "input", "output"]


def test_loads_save_to_disk_dataset(make_config, tmp_path):
    DatasetDict({"train": Dataset.from_dict({"x": [1]})}).save_to_disk(
        str(tmp_path / "raw" / "toy")
    )
    assert load_local_dataset("toy", "train", make_config())["x"] == [1]


def test_falls_back_when_raw_dir_is_empty(make_config, tmp_path):
    (tmp_path / "raw" / "toy").mkdir(parents=True)
    (tmp_path / "raw" / "toy" / ".gitkeep").touch()
    _write_chat_parquet(tmp_path / "fallback" / "toy-fallback" / "train_sft-0.parquet", ["a"])
    assert len(load_local_dataset("toy", "train_sft", make_config())) == 1


def test_missing_data_raises_helpful_error(make_config):
    with pytest.raises(FileNotFoundError, match="allow_download"):
        load_dataset_splits("toy", make_config())


def test_hub_download_when_allowed(make_config, tmp_path, monkeypatch):
    import src.utils.data_loader as module

    fake = DatasetDict({"train": Dataset.from_dict({"x": [1, 2]})})
    monkeypatch.setattr(module, "load_dataset", lambda hf_id: fake)
    with pytest.warns(UserWarning, match="Hugging Face Hub"):
        splits = load_dataset_splits("toy", make_config(), allow_download=True)
    assert len(splits["train"]) == 2
    assert (tmp_path / "raw" / "toy" / "dataset_dict.json").exists()


def test_messages_to_pair_variants():
    single = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
    ]
    assert messages_to_pair(single) == ("sys\n\nhi", "yo")
    multi = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d"},
    ]
    assert messages_to_pair(multi) == ("User: a\nAssistant: b\nUser: c", "d")
    assert messages_to_pair([{"role": "user", "content": "a"}]) is None


def test_to_prompt_response_alpaca_and_chat():
    alpaca = Dataset.from_dict(
        {
            "instruction": ["Add", "Empty"],
            "input": ["1+1", ""],
            "output": ["2", ""],
        }
    )
    pairs = to_prompt_response(alpaca, "alpaca")
    assert pairs["id"] == ["alpaca:0"] and pairs["prompt"] == ["Add\n\n1+1"]

    chat = Dataset.from_dict(
        {
            "messages": [[{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]],
            "category": ["Chat"],
        }
    )
    assert to_prompt_response(chat, "nr", [41])["id"] == ["nr:41"]
    with pytest.raises(ValueError):
        to_prompt_response(Dataset.from_dict({"foo": [1]}), "bad")


def test_build_candidate_pool_subsamples(make_config, tmp_path):
    _write_chat_parquet(tmp_path / "raw" / "toy" / "train_sft-0.parquet", ["a"] * 10)
    pool = build_candidate_pool(make_config(), sources=["toy"], max_per_source=4)
    assert len(pool) == 4
    assert set(pool.column_names) == {"id", "source", "category", "prompt", "response"}


def test_stratified_split_sizes_disjoint_and_deterministic():
    categories = ["a"] * 50 + ["b"] * 30 + ["c"] * 20
    ds = Dataset.from_dict({"category": categories, "i": list(range(100))})
    val, test = stratified_val_test_split(ds, n_val=20, seed=1)
    assert len(val) == 20 and len(test) == 80
    assert not set(val["i"]) & set(test["i"])
    assert [val["category"].count(c) for c in "abc"] == [10, 6, 4]
    again, _ = stratified_val_test_split(ds, n_val=20, seed=1)
    assert val["i"] == again["i"]
    with pytest.raises(ValueError):
        stratified_val_test_split(ds, n_val=100)


def test_load_val_test_splits_uses_config(make_config, tmp_path):
    cats = ["a", "b"] * 10
    _write_chat_parquet(tmp_path / "raw" / "no_robots" / "test_sft-0.parquet", cats)
    config = make_config()
    config.config["data"]["datasets"]["no_robots"] = {
        "local_dir": "no_robots",
        "fallback_dir": "x",
        "hf_id": "x/y",
        "sft_split": "train_sft",
        "test_split": "test_sft",
    }
    val, test = load_val_test_splits(config)
    assert len(val) == 4 and len(test) == 16
