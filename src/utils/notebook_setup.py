"""Notebook bootstrap: Colab detection, Drive mount, ``sys.path`` and config."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

from src.utils.config_loader import DEFAULT_COLAB_ROOT, ConfigLoader, is_colab


def find_project_root(start: str | Path | None = None) -> Path:
    """Closest parent of ``start`` that contains ``configs/config.yaml``.

    Falls back to ``$COLAB_DRIVE_ROOT`` (or the default Drive folder).
    """
    here = Path(start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "configs" / "config.yaml").exists():
            return candidate
    drive = Path(os.environ.get("COLAB_DRIVE_ROOT", DEFAULT_COLAB_ROOT))
    if (drive / "configs" / "config.yaml").exists():
        return drive
    raise FileNotFoundError(
        "configs/config.yaml bulunamadı; projeyi Colab VM'ine (zip/git) aktarın veya "
        "COLAB_DRIVE_ROOT değişkenini proje yoluna ayarlayın."
    )


def mount_drive() -> bool:
    """Mount Google Drive on Colab; returns True when mounted."""
    if not is_colab():
        return False
    from google.colab import drive  # type: ignore[import-not-found]

    try:
        drive.mount("/content/drive")
    except Exception as exc:  # harici sunucuda mount başarısız olabilir
        print(f"Drive bağlanamadı ({exc}); proje kökü mevcut dizinden bulunacak.")
        return False
    return True


def bootstrap(mount: bool = True) -> ConfigLoader:
    """Prepare a notebook session and return the ``ConfigLoader``.

    Mounts Drive (Colab), puts the repository root on ``sys.path``, makes it the
    working directory and creates the output folders.
    """
    if mount:
        mount_drive()
    root = find_project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)
    config = ConfigLoader(root / "configs" / "config.yaml")
    config.ensure_dirs()
    print(f"Ortam: {config.environment} | proje: {root}")
    print(f"Çıktılar: {config.tables_dir.parent}")
    return config


def mirror_to_drive(
    config: ConfigLoader, subdirs: tuple[str, ...] = ("tables", "figures")
) -> list[Path]:
    """Copy ``outputs/<subdir>`` to the Drive project when it is a different folder.

    On Colab the outputs are already written to Drive (``project_root``), so this
    is a no-op there; locally it mirrors to ``$COLAB_DRIVE_ROOT`` if it exists.
    """
    drive_env = os.environ.get("COLAB_DRIVE_ROOT")
    if not drive_env or not Path(drive_env).exists():
        return []
    drive = Path(drive_env)
    copied: list[Path] = []
    for sub in subdirs:
        source = config.project_root / "outputs" / sub
        target = drive / "outputs" / sub
        if not source.exists() or source.resolve() == target.resolve():
            continue
        shutil.copytree(source, target, dirs_exist_ok=True)
        copied.append(target)
    return copied


def require_env(*names: str) -> dict[str, Any]:
    """Raise a helpful error when environment variables are missing."""
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise EnvironmentError(
            f"Eksik ortam değişkeni: {', '.join(missing)} (.env dosyasını doldurun "
            "veya Colab'da os.environ ile ayarlayın)."
        )
    return {n: os.environ[n] for n in names}
