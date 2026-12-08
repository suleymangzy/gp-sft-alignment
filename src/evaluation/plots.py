"""Thesis figures (300 DPI PNG) built from the saved result tables."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

DPI = 300


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


def save_figure(fig: Any, path: str | Path) -> Path:
    """Save ``fig`` as PNG at 300 DPI (parents are created)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=DPI, bbox_inches="tight")
    return target


def plot_loss_curves(
    histories: dict[str, Sequence[dict[str, Any]]], path: str | Path,
    title: str = "SFT kayıp eğrileri",
) -> Path:
    """Train (thin) and validation (thick) loss against step for every run."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, hist) in enumerate(histories.items()):
        color = f"C{i}"
        frame = pd.DataFrame(list(hist))
        train, val = frame[frame["type"] == "train"], frame[frame["type"] == "val"]
        ax.plot(train["step"], train["loss"], color=color, alpha=0.35, lw=1)
        if len(val):
            ax.plot(val["step"], val["loss"], color=color, lw=2, marker="o", label=name)
        else:
            ax.plot([], [], color=color, label=name)
    ax.set(xlabel="Adım", ylabel="Kayıp", title=title)
    ax.legend()
    ax.grid(alpha=0.3)
    path = save_figure(fig, path)
    plt.close(fig)
    return path


def plot_bars(
    frame: pd.DataFrame, x: str, y: str, path: str | Path, title: str,
    ylabel: str, hue: str | None = None, hline: float | None = None,
) -> Path:
    """Generic (grouped) bar chart."""
    import seaborn as sns

    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=frame, x=x, y=y, hue=hue, ax=ax)
    if hline is not None:
        ax.axhline(hline, color="k", ls="--", lw=1)
    ax.set(title=title, ylabel=ylabel, xlabel="")
    ax.tick_params(axis="x", rotation=30)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.grid(axis="y", alpha=0.3)
    path = save_figure(fig, path)
    plt.close(fig)
    return path


def plot_win_rates(judge: pd.DataFrame, path: str | Path) -> Path:
    """Raw vs length-controlled win-rate for every comparison and prompt set."""
    data = judge.assign(pair=judge["model_a"] + "\nvs " + judge["model_b"])
    long = data.melt(
        id_vars=["pair", "prompt_set"], value_vars=["win_rate", "lc_win_rate"],
        var_name="metric", value_name="win",
    )
    long["group"] = long["prompt_set"] + " / " + long["metric"]
    return plot_bars(long, "pair", "win", path, "GPT-4o hakem: Win-Rate (%)",
                     "Win-Rate (%)", hue="group", hline=50.0)


def plot_training_histories(run_root: str | Path, path: str | Path, title: str) -> Path | None:
    """Loss curves of every ``<run_root>/<run>/history.json``."""
    hist = {}
    for file in sorted(Path(run_root).glob("*/history.json")):
        hist[file.parent.name] = json.loads(file.read_text(encoding="utf-8"))
    return plot_loss_curves(hist, path, title) if hist else None
