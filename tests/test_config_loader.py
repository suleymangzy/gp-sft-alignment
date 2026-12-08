import pytest

from src.utils.config_loader import REPO_ROOT, ConfigLoader


def test_default_config_has_expected_sections():
    config = ConfigLoader(environment="local")
    assert config.get("models", "proxy_model") == "Qwen/Qwen2.5-0.5B-Base"
    assert config.get("preprocessing", "num_clusters") == 20
    assert config.get("gp", "val_samples") == 250
    assert config.data_root == REPO_ROOT / "Datasets"
    assert config.processed_dir == REPO_ROOT / "data" / "processed"
    for name in config.get("data", "datasets"):
        assert (config.dataset_dir(name)).parent == config.data_root


def test_get_missing_key_and_default(make_config):
    config = make_config()
    assert config.get("nope", default=5) == 5
    with pytest.raises(KeyError):
        config.get("nope")


def test_dataset_dir(make_config, tmp_path):
    config = make_config()
    assert config.dataset_dir("toy") == tmp_path / "raw" / "toy"
    with pytest.raises(KeyError):
        config.dataset_config("missing")


def test_data_root_env_override(make_config, monkeypatch, tmp_path):
    config = make_config()
    monkeypatch.setenv("GP_SFT_DATA_ROOT", str(tmp_path / "elsewhere"))
    assert config.data_root == tmp_path / "elsewhere"


def test_colab_environment_uses_drive_root(make_config, monkeypatch, tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    monkeypatch.setenv("COLAB_DRIVE_ROOT", str(drive))
    config = make_config()
    config.environment = "colab"
    assert config.is_colab
    assert config.project_root == drive
    assert config.resolve("Datasets") == drive / "Datasets"
    assert config.resolve(tmp_path / "abs") == tmp_path / "abs"


def test_ensure_dirs_creates_outputs(make_config, tmp_path):
    config = make_config()
    config.ensure_dirs()
    assert (tmp_path / "ckpt").is_dir() and (tmp_path / "logs").is_dir()


def test_invalid_environment_rejected(make_config):
    config = make_config()
    with pytest.raises(ValueError):
        ConfigLoader(config.config_path, environment="cloud")
