"""Shared test helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from src.utils.config_loader import ConfigLoader


@pytest.fixture
def make_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build a ConfigLoader whose data dirs live under ``tmp_path``."""
    monkeypatch.delenv("GP_SFT_DATA_ROOT", raising=False)

    def _make(**data_overrides: Any) -> ConfigLoader:
        config = {
            "project": {"seed": 7},
            "paths": {
                "processed": str(tmp_path / "processed"),
                "checkpoints": str(tmp_path / "ckpt"),
                "figures": str(tmp_path / "fig"),
                "tables": str(tmp_path / "tab"),
                "logs": str(tmp_path / "logs"),
            },
            "gp": {"val_samples": 4, "val_stratify_by": "category"},
            "data": {
                "raw_dir": str(tmp_path / "raw"),
                "fallback_root": str(tmp_path / "fallback"),
                "allow_hf_download": False,
                "datasets": {
                    "toy": {
                        "local_dir": "toy",
                        "fallback_dir": "toy-fallback",
                        "hf_id": "org/toy",
                        "sft_split": "train_sft",
                        "test_split": "test_sft",
                    }
                },
                **data_overrides,
            },
        }
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return ConfigLoader(path, environment="local")

    return _make
