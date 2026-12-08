"""Load ``configs/config.yaml`` and resolve paths for local or Colab runs."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"
DEFAULT_COLAB_ROOT = "/content/drive/MyDrive/gp-sft-alignment"

_MISSING = object()


def is_colab() -> bool:
    """Return True when running inside Google Colab."""
    return (
        "google.colab" in sys.modules
        or "COLAB_RELEASE_TAG" in os.environ
        or "COLAB_GPU" in os.environ
    )


class ConfigLoader:
    """Read the YAML config and resolve data/output directories.

    The environment (``"local"`` or ``"colab"``) is detected automatically.
    On Colab the project root is ``$COLAB_DRIVE_ROOT`` (default
    ``/content/drive/MyDrive/gp-sft-alignment``); locally it is the repository
    root. Relative paths in the config are resolved against that root.
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        environment: str | None = None,
    ) -> None:
        """Load the config.

        Args:
            config_path: YAML file; defaults to ``configs/config.yaml``.
            environment: Force ``"local"`` or ``"colab"`` instead of detecting.
        """
        self.config_path = Path(config_path or DEFAULT_CONFIG_PATH).resolve()
        self._load_dotenv()
        with self.config_path.open(encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"Config must be a YAML mapping: {self.config_path}")
        self.config: dict[str, Any] = loaded

        if environment is None:
            environment = "colab" if is_colab() else "local"
        if environment not in {"local", "colab"}:
            raise ValueError(f"Unknown environment {environment!r}")
        self.environment = environment

    @staticmethod
    def _load_dotenv() -> None:
        """Load a ``.env`` file when python-dotenv is installed."""
        try:
            from dotenv import load_dotenv
        except ImportError:
            return
        load_dotenv(REPO_ROOT / ".env", override=False)

    @property
    def is_colab(self) -> bool:
        """Whether the resolved environment is Colab."""
        return self.environment == "colab"

    @property
    def project_root(self) -> Path:
        """Directory that relative config paths are resolved against."""
        if self.is_colab:
            root = Path(os.environ.get("COLAB_DRIVE_ROOT", DEFAULT_COLAB_ROOT))
            if root.exists():
                return root
            warnings.warn(
                f"Colab project root {root} not found (is Drive mounted?); "
                f"falling back to {REPO_ROOT}.",
                stacklevel=2,
            )
        return REPO_ROOT

    def resolve(self, path: str | Path) -> Path:
        """Resolve ``path`` against the project root if it is relative."""
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.project_root / candidate

    def get(self, *keys: str, default: Any = _MISSING) -> Any:
        """Fetch a nested value, e.g. ``get("gp", "population_size")``."""
        node: Any = self.config
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                if default is _MISSING:
                    raise KeyError(f"Missing config key: {'.'.join(keys)}")
                return default
            node = node[key]
        return node

    def section(self, name: str) -> dict[str, Any]:
        """Return a top-level config section."""
        return self.get(name)

    @property
    def seed(self) -> int:
        """Global random seed."""
        return int(self.get("project", "seed", default=42))

    @property
    def raw_dir(self) -> Path:
        """Raw dataset root (``GP_SFT_DATA_ROOT`` overrides the config)."""
        override = os.environ.get("GP_SFT_DATA_ROOT")
        return self.resolve(override or self.get("data", "raw_dir"))

    @property
    def fallback_root(self) -> Path:
        """Secondary dataset root searched when ``raw_dir`` has no data."""
        return self.resolve(self.get("data", "fallback_root"))

    @property
    def processed_dir(self) -> Path:
        """Directory for preprocessing artifacts."""
        return self.resolve(self.get("paths", "processed"))

    @property
    def checkpoints_dir(self) -> Path:
        """Directory for GP / LoRA checkpoints."""
        return self.resolve(self.get("paths", "checkpoints"))

    @property
    def figures_dir(self) -> Path:
        """Directory for figures."""
        return self.resolve(self.get("paths", "figures"))

    @property
    def tables_dir(self) -> Path:
        """Directory for result tables."""
        return self.resolve(self.get("paths", "tables"))

    @property
    def logs_dir(self) -> Path:
        """Directory for training logs."""
        return self.resolve(self.get("paths", "logs"))

    def ensure_dirs(self) -> None:
        """Create the output directories if they do not exist."""
        for directory in (
            self.processed_dir,
            self.checkpoints_dir,
            self.figures_dir,
            self.tables_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def dataset_config(self, name: str) -> dict[str, Any]:
        """Return the ``data.datasets.<name>`` entry."""
        datasets: dict[str, Any] = self.get("data", "datasets")
        if name not in datasets:
            raise KeyError(
                f"Unknown dataset {name!r}; configured: {', '.join(sorted(datasets))}"
            )
        return datasets[name]

    def dataset_dirs(self, name: str) -> list[Path]:
        """Candidate local directories for a dataset, in priority order."""
        entry = self.dataset_config(name)
        return [
            self.raw_dir / entry["local_dir"],
            self.fallback_root / entry["fallback_dir"],
        ]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Return the raw config dictionary."""
    return ConfigLoader(config_path).config
