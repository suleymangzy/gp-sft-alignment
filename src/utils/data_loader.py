"""Dataset loading from ``Datasets/<dir>/`` and split helpers.

Resolution for each dataset (see ``data`` in ``configs/config.yaml``):

1. ``<data_root>/<dir>`` (default ``Datasets/``; ``GP_SFT_DATA_ROOT`` overrides).
2. If missing and ``allow_download`` is enabled, only the files matching
   ``hf_patterns`` are fetched from the Hugging Face Hub into that directory.

Supported on-disk formats are auto-detected: ``save_to_disk`` Arrow
directories, Parquet, JSON/JSONL and CSV. The split name is inferred from the
file name (``train_sft-00000-of-00001.parquet`` -> ``train_sft``; anything
without a split prefix is ``train``).
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from datasets import (
    Dataset,
    DatasetDict,
    concatenate_datasets,
    load_dataset,
    load_from_disk,
)
from src.utils.config_loader import ConfigLoader

_SPLIT_PREFIXES = ("train", "test", "val", "validation", "dev")
_SHARD_SUFFIX = re.compile(r"-\d+(?:-of-\d+(?:-[0-9a-f]+)?)?$")
# (datasets builder name, extensions); the first format with files wins.
_FORMATS: tuple[tuple[str, frozenset[str]], ...] = (
    ("parquet", frozenset({".parquet"})),
    ("json", frozenset({".jsonl", ".json"})),
    ("csv", frozenset({".csv"})),
)

PAIR_COLUMNS = ("id", "source", "category", "prompt", "response")


def infer_split_name(path: Path) -> str:
    """Infer the split name from a data file name."""
    stem = _SHARD_SUFFIX.sub("", path.stem)
    return stem if stem.startswith(_SPLIT_PREFIXES) else "train"


def _find_data_files(directory: Path) -> tuple[str, dict[str, list[str]]] | None:
    """Find data files and group them by split for the first matching format."""
    visible = [
        p
        for p in directory.rglob("*")
        if p.is_file() and not any(part.startswith(".") for part in p.parts)
    ]
    for builder, extensions in _FORMATS:
        files = sorted(p for p in visible if p.suffix.lower() in extensions)
        if files:
            grouped: dict[str, list[str]] = {}
            for file in files:
                grouped.setdefault(infer_split_name(file), []).append(str(file))
            return builder, grouped
    return None


def load_directory(directory: Path) -> DatasetDict | None:
    """Load a dataset directory, or return None if it holds no data."""
    if not directory.is_dir():
        return None
    if (directory / "dataset_dict.json").exists():
        return load_from_disk(str(directory))
    if (directory / "state.json").exists():
        return DatasetDict({"train": load_from_disk(str(directory))})
    found = _find_data_files(directory)
    if found is None:
        return None
    builder, data_files = found
    return load_dataset(builder, data_files=data_files)


def _download_from_hub(
    hf_id: str, target: Path, patterns: Sequence[str] | None = None
) -> None:
    """Download only ``patterns`` of dataset repo ``hf_id`` into ``target``."""
    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=hf_id,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=list(patterns) if patterns else None,
    )


def load_dataset_splits(
    name: str,
    config: ConfigLoader | None = None,
    allow_download: bool | None = None,
) -> DatasetDict:
    """Load all splits of a configured dataset.

    Args:
        name: Key under ``data.datasets`` in the config.
        config: Config loader; a default one is created if omitted.
        allow_download: Download from the Hub when no local data exists.
            Defaults to ``data.allow_hf_download``.

    Raises:
        FileNotFoundError: If no local data exists and downloading is disabled.
    """
    config = config or ConfigLoader()
    entry = config.dataset_config(name)
    directory = config.dataset_dir(name)

    loaded = load_directory(directory)
    if loaded is not None:
        return loaded

    if allow_download is None:
        allow_download = bool(config.get("data", "allow_hf_download", default=False))
    if allow_download:
        warnings.warn(
            f"No local data for {name!r} ({directory}); downloading "
            f"{entry['hf_id']} from the Hugging Face Hub.",
            stacklevel=2,
        )
        _download_from_hub(entry["hf_id"], directory, entry.get("hf_patterns"))
        loaded = load_directory(directory)
        if loaded is not None:
            return loaded
    raise FileNotFoundError(
        f"No data found for {name!r} in {directory}. Copy the dataset there or set "
        f"data.allow_hf_download: true to fetch {entry['hf_id']}."
    )


def resolve_split(splits: DatasetDict, wanted: str) -> str:
    """Return ``wanted`` if present, else its Hub-style alias (``*_sft`` -> ``*``)."""
    if wanted in splits:
        return wanted
    alias = wanted.removesuffix("_sft")
    if alias in splits:
        return alias
    raise KeyError(f"Split {wanted!r} not found; available: {sorted(splits)}")


def load_local_dataset(
    name: str,
    split: str | None = None,
    config: ConfigLoader | None = None,
    allow_download: bool | None = None,
) -> Dataset | DatasetDict:
    """Load a dataset; return one split if ``split`` is given, else all."""
    splits = load_dataset_splits(name, config, allow_download)
    return splits if split is None else splits[resolve_split(splits, split)]


def _text(value: Any) -> str:
    """Coerce a possibly-missing value to a stripped string."""
    return "" if value is None else str(value).strip()


def messages_to_pair(messages: Sequence[dict[str, str]]) -> tuple[str, str] | None:
    """Split a chat into ``(prompt, final assistant response)``.

    A single user turn becomes the prompt (with the system prompt prepended if
    any); multi-turn chats are flattened to ``Role: content`` lines.
    """
    last = max(
        (i for i, m in enumerate(messages) if m.get("role") == "assistant"),
        default=None,
    )
    if last is None:
        return None
    response = _text(messages[last].get("content"))
    history = messages[:last]
    system = [_text(m.get("content")) for m in history if m.get("role") == "system"]
    turns = [m for m in history if m.get("role") != "system"]
    if len(turns) == 1:
        prompt = "\n\n".join([*system, _text(turns[0].get("content"))])
    else:
        prompt = "\n".join(
            f"{m['role'].capitalize()}: {_text(m.get('content'))}" for m in history
        )
    return prompt.strip(), response


def to_prompt_response(
    dataset: Dataset,
    source: str,
    original_indices: Sequence[int] | None = None,
) -> Dataset:
    """Normalize a raw dataset to ``PAIR_COLUMNS`` (empty pairs are dropped).

    Handles Alpaca-style (``instruction``/``input``/``output``) and chat-style
    (``messages``) datasets such as No Robots and UltraFeedback.
    """
    columns = set(dataset.column_names)
    if "messages" in columns:
        needed = ["messages", *(["category"] if "category" in columns else [])]
    elif "instruction" in columns and "output" in columns:
        needed = [c for c in ("instruction", "input", "output") if c in columns]
    else:
        raise ValueError(f"Unsupported schema for {source!r}: {sorted(columns)}")

    rows: dict[str, list[Any]] = {name: [] for name in PAIR_COLUMNS}
    for position, row in enumerate(dataset.select_columns(needed)):
        if "messages" in row:
            pair = messages_to_pair(row["messages"])
            category = _text(row.get("category"))
        else:
            instruction, extra = _text(row["instruction"]), _text(row.get("input"))
            pair = ("\n\n".join(p for p in (instruction, extra) if p), row["output"])
            category = ""
        if pair is None or not _text(pair[0]) or not _text(pair[1]):
            continue
        index = (
            position if original_indices is None else int(original_indices[position])
        )
        rows["id"].append(f"{source}:{index}")
        rows["source"].append(source)
        rows["category"].append(category)
        rows["prompt"].append(pair[0])
        rows["response"].append(_text(pair[1]))
    return Dataset.from_dict(rows)


def build_candidate_pool(
    config: ConfigLoader | None = None,
    sources: Sequence[str] | None = None,
    max_per_source: int | None = None,
    seed: int | None = None,
) -> Dataset:
    """Build the pooled ``(prompt, response)`` candidate set for preprocessing.

    Defaults come from ``preprocessing.pool_sources`` and
    ``preprocessing.max_samples_per_source``; each source contributes its
    configured ``sft_split``.
    """
    config = config or ConfigLoader()
    sources = sources or config.get("preprocessing", "pool_sources")
    if max_per_source is None:
        max_per_source = config.get("preprocessing", "max_samples_per_source")
    rng = np.random.default_rng(config.seed if seed is None else seed)

    parts: list[Dataset] = []
    for source in sources:
        splits = load_dataset_splits(source, config)
        data = splits[resolve_split(splits, config.dataset_config(source)["sft_split"])]
        indices = np.arange(len(data))
        if max_per_source is not None and len(data) > max_per_source:
            indices = np.sort(rng.choice(len(data), int(max_per_source), replace=False))
            data = data.select(indices)
        parts.append(to_prompt_response(data, source, indices))
    return concatenate_datasets(parts)


def stratified_val_test_split(
    dataset: Dataset,
    n_val: int = 250,
    stratify_col: str = "category",
    seed: int = 42,
) -> tuple[Dataset, Dataset]:
    """Split into a category-stratified validation set and a disjoint test set.

    Validation quotas are proportional to category frequency (largest-remainder
    rounding), so exactly ``n_val`` rows are drawn; the remainder is the test
    set.
    """
    if not 0 < n_val < len(dataset):
        raise ValueError(f"n_val must be in (0, {len(dataset)}), got {n_val}")
    labels = np.asarray(dataset[stratify_col])
    categories = sorted(set(labels.tolist()))
    counts = {c: int((labels == c).sum()) for c in categories}
    quota = {c: n_val * counts[c] / len(labels) for c in categories}
    alloc = {c: int(np.floor(quota[c])) for c in categories}
    by_remainder = sorted(categories, key=lambda c: quota[c] - alloc[c], reverse=True)
    for category in by_remainder[: n_val - sum(alloc.values())]:
        alloc[category] += 1

    rng = np.random.default_rng(seed)
    val_idx: list[int] = []
    for category in categories:
        members = np.flatnonzero(labels == category)
        val_idx.extend(rng.choice(members, min(alloc[category], len(members)), False))
    val_sorted = np.sort(np.asarray(val_idx, dtype=int))
    test_sorted = np.setdiff1d(np.arange(len(dataset)), val_sorted)
    return dataset.select(val_sorted), dataset.select(test_sorted)


def load_val_test_splits(
    config: ConfigLoader | None = None,
) -> tuple[Dataset, Dataset]:
    """Build ``D_val-250`` and a disjoint test set from the No Robots test split."""
    config = config or ConfigLoader()
    splits = load_dataset_splits("no_robots", config)
    split_name = config.dataset_config("no_robots")["test_split"]
    test = splits[resolve_split(splits, split_name)]
    return stratified_val_test_split(
        test,
        n_val=int(config.get("gp", "val_samples")),
        stratify_col=str(config.get("gp", "val_stratify_by", default="category")),
        seed=config.seed,
    )
