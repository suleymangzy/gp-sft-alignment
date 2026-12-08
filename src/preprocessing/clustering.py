"""Embedding + K-Means clustering of the candidate pool.

Produces, for every sample, its cluster label and the cosine distance to each
K-Means centroid (``d_cos`` is the distance to its own centroid and feeds the
``D_div`` feature).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.utils.config_loader import ConfigLoader

CLUSTERING_FILENAME = "clustering.npz"


@dataclass
class ClusteringResult:
    """K-Means output for ``N`` samples and ``M`` clusters."""

    labels: np.ndarray  # (N,) int cluster ids in [0, M)
    centroids: np.ndarray  # (M, D) centroids in embedding space
    distances: np.ndarray  # (N, M) cosine distance to every centroid
    d_cos: np.ndarray  # (N,) cosine distance to the assigned centroid
    embeddings: np.ndarray | None = None  # (N, D), optional

    @property
    def num_clusters(self) -> int:
        """Number of clusters ``M``."""
        return int(self.centroids.shape[0])


def embed_texts(
    texts: Sequence[str],
    model_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 256,
    device: str | None = None,
    max_seq_length: int = 512,
    show_progress: bool = True,
) -> np.ndarray:
    """Embed texts with a SentenceTransformer model.

    Returns:
        L2-normalized float32 array of shape ``(len(texts), dim)``
        (``dim`` is 384 for ``bge-small-en-v1.5``).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    embeddings = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )
    return np.asarray(embeddings, dtype=np.float32)


def cosine_distances(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance ``1 - cos`` of shape ``(N, M)``."""
    v = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    c = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    return np.clip(1.0 - v @ c.T, 0.0, 2.0)


def cluster_embeddings(
    embeddings: np.ndarray,
    num_clusters: int = 20,
    seed: int = 42,
    keep_embeddings: bool = False,
) -> ClusteringResult:
    """Run K-Means and compute cosine distances to the centroids."""
    from sklearn.cluster import KMeans

    if len(embeddings) < num_clusters:
        raise ValueError(f"Need at least {num_clusters} samples, got {len(embeddings)}")
    kmeans = KMeans(n_clusters=num_clusters, n_init=10, random_state=seed)
    labels = kmeans.fit_predict(embeddings)
    centroids = kmeans.cluster_centers_.astype(np.float32)
    distances = cosine_distances(embeddings, centroids).astype(np.float32)
    d_cos = distances[np.arange(len(labels)), labels]
    return ClusteringResult(
        labels=labels.astype(np.int64),
        centroids=centroids,
        distances=distances,
        d_cos=d_cos,
        embeddings=embeddings if keep_embeddings else None,
    )


def save_clustering_result(
    result: ClusteringResult,
    path: str | Path,
    ids: Sequence[str] | None = None,
) -> Path:
    """Save the result (and optional sample ids) as a compressed ``.npz``."""
    arrays: dict[str, np.ndarray] = {
        "labels": result.labels,
        "centroids": result.centroids,
        "distances": result.distances,
        "d_cos": result.d_cos,
    }
    if result.embeddings is not None:
        arrays["embeddings"] = result.embeddings
    if ids is not None:
        arrays["ids"] = np.asarray(ids, dtype=str)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    return target


def load_clustering_result(path: str | Path) -> ClusteringResult:
    """Load a result saved by :func:`save_clustering_result`."""
    with np.load(Path(path)) as data:
        return ClusteringResult(
            labels=data["labels"],
            centroids=data["centroids"],
            distances=data["distances"],
            d_cos=data["d_cos"],
            embeddings=data["embeddings"] if "embeddings" in data else None,
        )


def run_clustering(
    texts: Sequence[str],
    ids: Sequence[str] | None = None,
    config: ConfigLoader | None = None,
    save: bool = True,
    device: str | None = None,
) -> ClusteringResult:
    """Embed ``texts``, cluster them with config settings and optionally save.

    The result is written to ``<processed_dir>/clustering.npz``.
    """
    config = config or ConfigLoader()
    pre = config.section("preprocessing")
    embeddings = embed_texts(
        texts,
        model_name=config.get("models", "embedding_model"),
        batch_size=int(pre.get("embedding_batch_size", 256)),
        device=device,
    )
    result = cluster_embeddings(embeddings, int(pre["num_clusters"]), config.seed)
    if save:
        save_clustering_result(
            result, config.processed_dir / CLUSTERING_FILENAME, ids=ids
        )
    return result
