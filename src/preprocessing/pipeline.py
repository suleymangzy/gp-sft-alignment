"""Command-line preprocessing: candidate pool -> K-Means clusters -> 6 features.

Usage::

    python -m src.preprocessing.pipeline          # skips finished steps
    python -m src.preprocessing.pipeline --force  # recompute everything
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import pandas as pd

from src.preprocessing.clustering import load_clustering_result, run_clustering
from src.preprocessing.feature_extraction import run_feature_pipeline
from src.utils.config_loader import ConfigLoader
from src.utils.data_loader import build_candidate_pool


def run_preprocessing(config: ConfigLoader, force: bool = False) -> None:
    """Run clustering and feature extraction, reusing finished outputs unless ``force``."""
    config.ensure_dirs()
    pool = build_candidate_pool(config).to_pandas()
    print(f"Aday havuzu: {len(pool)} örnek")

    cluster_file = config.processed_dir / "clustering.npz"
    if cluster_file.exists() and not force:
        clustering = load_clustering_result(cluster_file)
        print("Mevcut kümeleme yüklendi")
    else:
        texts = (pool["prompt"] + "\n" + pool["response"]).tolist()
        clustering = run_clustering(texts, ids=pool["id"].tolist(), config=config)

    raw_file = config.processed_dir / "features_raw.parquet"
    norm_file = config.processed_dir / "features_normalized.parquet"
    if raw_file.exists() and norm_file.exists() and not force:
        print("Mevcut öznitelikler var; atlandı")
        return
    raw, _, paths = run_feature_pipeline(
        pool["id"].tolist(), pool["prompt"].tolist(), pool["response"].tolist(),
        clustering.d_cos, config=config,
    )
    print(pd.DataFrame(raw).describe().round(3))
    print(paths)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run_preprocessing(ConfigLoader(args.config), force=args.force)


if __name__ == "__main__":
    main()
