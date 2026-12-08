"""Generate evaluation responses for every trained adapter and measure KL.

Responses are produced greedily on (a) the unseen No Robots test set and
(b) MT-Bench turn-1 prompts. One JSONL file per ``(model, prompt_set)`` is
stored under ``outputs/tables/generations`` and re-used when it exists
(resume). Completion token ids are kept so the token-level ``KL(policy || SFT
backbone)`` can be measured on exactly the generated tokens.
"""

from __future__ import annotations

import gc
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.metrics import ResourceTracker, mean_response_length
from src.training.common import BACKBONE_SHORT, METHODS, alignment_output_dir
from src.training.sft_trainer import model_name as sft_model_name
from src.training.sft_trainer import sft_output_dir
from src.utils.checkpoint_io import atomic_write_json
from src.utils.data_loader import (
    load_dataset_splits,
    load_val_test_splits,
    resolve_split,
    to_prompt_response,
)

PROMPT_SETS = ("no_robots", "mt_bench")
SFT_PREFIX = "Model_SFT-"
_SHORT_TO_BACKBONE = {v: k for k, v in BACKBONE_SHORT.items()}
_METHOD_BY_NAME = {v: k for k, v in METHODS.items()}


def generations_dir(config: Any) -> Path:
    """Directory holding the generation JSONL files."""
    return config.tables_dir / "generations"


def adapter_dir_for(config: Any, name: str) -> Path:
    """Adapter directory of ``Model_SFT-<variant>`` or ``Model_<B>-<METHOD>``."""
    if name.startswith(SFT_PREFIX):
        return sft_output_dir(config, name[len(SFT_PREFIX):]) / "adapter"
    return alignment_output_dir(config, name) / "adapter"


def backbone_of(name: str) -> str | None:
    """SFT backbone of an aligned model (``Model_GP-DPO -> GP-Strat1k``)."""
    if name.startswith(SFT_PREFIX):
        return None
    short, _, _ = name[len("Model_"):].rpartition("-")
    return _SHORT_TO_BACKBONE.get(short)


def available_models(config: Any) -> list[str]:
    """Names of all models whose adapter exists on disk."""
    names = [sft_model_name(v) for v in BACKBONE_SHORT if v != "Full"]
    names.append(sft_model_name("Full"))
    for short in BACKBONE_SHORT.values():
        names.extend(f"Model_{short}-{m}" for m in METHODS.values())
    return [n for n in names if adapter_dir_for(config, n).exists()]


def load_prompt_sets(config: Any) -> dict[str, list[dict[str, str]]]:
    """``{"no_robots": [...], "mt_bench": [...]}`` of ``{id, prompt, category}``."""
    n_test = int(config.get("evaluation", "num_test_prompts"))
    _, test = load_val_test_splits(config)
    test = to_prompt_response(test, "no_robots")
    sets: dict[str, list[dict[str, str]]] = {
        "no_robots": [
            {"id": r["id"], "prompt": r["prompt"], "category": r["category"]}
            for r in test.select(range(min(n_test, len(test))))
        ]
    }
    splits = load_dataset_splits("mt_bench_prompts", config)
    data = splits[resolve_split(splits, config.dataset_config("mt_bench_prompts")["sft_split"])]
    sets["mt_bench"] = [
        {"id": f"mt_bench:{r['prompt_id']}", "prompt": str(list(r["prompt"])[0]),
         "category": str(r["category"])}
        for r in data
    ]
    return sets


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def generate_for_model(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[dict[str, str]],
    out_path: str | Path,
    batch_size: int = 8,
    max_new_tokens: int = 512,
    max_prompt_tokens: int = 512,
    resume: bool = True,
    log: Any = print,
) -> list[dict[str, Any]]:
    """Greedy generations for ``prompts``, appended to ``out_path`` per batch."""
    from src.utils.modeling import sample_completions

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(path) if resume and path.exists() else []
    if not resume and path.exists():
        path.unlink()
    done = {r["id"] for r in rows}
    todo = [p for p in prompts if p["id"] not in done]
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        comps = sample_completions(
            model, tokenizer, [p["prompt"] for p in batch], 1, max_new_tokens,
            False, max_prompt_tokens=max_prompt_tokens,
        )
        with path.open("a", encoding="utf-8") as handle:
            for p, c in zip(batch, comps):
                row = {**p, "response": c.text, "prompt_ids": c.prompt_ids,
                       "completion_ids": c.completion_ids, "finished": c.finished,
                       "n_tokens": len(c.completion_ids)}
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        log(f"  {path.stem}: {min(start + batch_size, len(todo))}/{len(todo)}")
    order = {p["id"]: i for i, p in enumerate(prompts)}
    return sorted((r for r in rows if r["id"] in order), key=lambda r: order[r["id"]])


def kl_to_backbone(
    model: Any,
    rows: Sequence[dict[str, Any]],
    policy_adapter: str,
    ref_adapter: str,
    pad_id: int,
    micro_batch_size: int = 2,
) -> dict[str, float]:
    """Mean token-level ``KL(policy || reference)`` on saved generations."""
    import numpy as np
    import torch

    from src.evaluation.metrics import token_level_kl
    from src.utils.modeling import collate, model_device

    device = model_device(model)
    total, count = 0.0, 0
    usable = [r for r in rows if r["completion_ids"]]
    for start in range(0, len(usable), micro_batch_size):
        batch = usable[start : start + micro_batch_size]
        enc = [
            (np.asarray(r["prompt_ids"] + r["completion_ids"], dtype=np.int32),
             len(r["prompt_ids"]))
            for r in batch
        ]
        ids, attn, resp = collate(enc, pad_id, device)
        with torch.no_grad():
            model.set_adapter(policy_adapter)
            lp = model(input_ids=ids, attention_mask=attn).logits[:, :-1]
            model.set_adapter(ref_adapter)
            lq = model(input_ids=ids, attention_mask=attn).logits[:, :-1]
        stats = token_level_kl(lp, lq, resp[:, 1:])
        total += stats["kl_sum"]
        count += stats["n_tokens"]
    return {"kl_mean": total / max(count, 1), "kl_tokens": float(count)}


def run_generation(
    config: Any,
    models: Sequence[str] | None = None,
    prompt_sets: dict[str, list[dict[str, str]]] | None = None,
    resume: bool = True,
    log: Any = print,
) -> pd.DataFrame:
    """Generate responses + stats for all available models; saves a table.

    Writes ``outputs/tables/generation_stats.{csv,json}`` with mean response
    length, KL to the SFT backbone, generation time and peak VRAM.
    """
    import torch

    from src.utils.modeling import load_base_model, load_tokenizer

    ev = config.section("evaluation")
    names = list(models) if models else available_models(config)
    prompt_sets = prompt_sets or load_prompt_sets(config)
    target = config.get("models", "target_model")
    tokenizer = load_tokenizer(target)
    base = load_base_model(target, quantize=True)
    out_dir = generations_dir(config)
    stats_path = config.tables_dir / "generation_stats.json"
    stats: list[dict[str, Any]] = (
        json.loads(stats_path.read_text(encoding="utf-8"))
        if resume and stats_path.exists() else []
    )
    finished = {(s["model"], s["prompt_set"]) for s in stats}

    from peft import PeftModel

    model: Any = None
    loaded: dict[str, str] = {}
    try:
        for name in names:
            if all((name, ps) in finished for ps in prompt_sets):
                continue
            adapter = str(adapter_dir_for(config, name))
            if model is None:
                model = PeftModel.from_pretrained(base, adapter, adapter_name=name)
            else:
                model.load_adapter(adapter, adapter_name=name)
            loaded[name] = adapter
            model.set_adapter(name)
            backbone = backbone_of(name)
            ref_name = sft_model_name(backbone) if backbone else None
            if ref_name and ref_name not in loaded:
                model.load_adapter(str(adapter_dir_for(config, ref_name)), adapter_name=ref_name)
                loaded[ref_name] = ""
            for set_name, prompts in prompt_sets.items():
                if (name, set_name) in finished:
                    continue
                log(f"[{name}] {set_name} ({len(prompts)} prompt)")
                model.set_adapter(name)
                with ResourceTracker() as tracker:
                    rows = generate_for_model(
                        model, tokenizer, prompts,
                        out_dir / f"{name}__{set_name}.jsonl",
                        int(ev["generation_batch_size"]), int(ev["max_new_tokens"]),
                        resume=resume, log=log,
                    )
                entry: dict[str, Any] = {
                    "model": name, "prompt_set": set_name, "n": len(rows),
                    "finished_frac": float(sum(r["finished"] for r in rows) / max(len(rows), 1)),
                }
                lengths = mean_response_length([r["n_tokens"] for r in rows])
                entry.update({f"tokens_{k}": v for k, v in lengths.items()})
                if ref_name:
                    kl = kl_to_backbone(
                        model, rows[: int(ev["kl_num_prompts"])], name, ref_name,
                        tokenizer.pad_token_id,
                    )
                    entry.update(kl)
                entry.update(tracker.report())
                stats.append(entry)
                atomic_write_json(stats_path, stats)
    finally:
        del model, base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    frame = pd.DataFrame(stats)
    frame.to_csv(config.tables_dir / "generation_stats.csv", index=False)
    return frame


def load_generations(config: Any, name: str, prompt_set: str) -> list[dict[str, Any]]:
    """Read saved generations of ``name`` on ``prompt_set``."""
    path = generations_dir(config) / f"{name}__{prompt_set}.jsonl"
    return _read_jsonl(path) if path.exists() else []
