import numpy as np
import pytest

pytest.importorskip("sklearn")

from src.preprocessing.clustering import (  # noqa: E402
    cluster_embeddings,
    cosine_distances,
    load_clustering_result,
    save_clustering_result,
)


def _blobs(per_cluster: int = 30, clusters: int = 4, dim: int = 16) -> np.ndarray:
    rng = np.random.default_rng(0)
    centers = np.eye(dim)[:clusters] * 5
    points = [c + rng.normal(scale=0.1, size=(per_cluster, dim)) for c in centers]
    data = np.vstack(points)
    return (data / np.linalg.norm(data, axis=1, keepdims=True)).astype(np.float32)


def test_cosine_distances_known_values():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
    centroids = np.array([[2.0, 0.0], [-1.0, 0.0]])
    expected = np.array([[0.0, 2.0], [1.0, 1.0]])
    np.testing.assert_allclose(cosine_distances(vectors, centroids), expected, atol=1e-9)


def test_cluster_embeddings_recovers_blobs():
    data = _blobs()
    result = cluster_embeddings(data, num_clusters=4, seed=1)
    assert result.labels.shape == (120,) and result.num_clusters == 4
    assert result.distances.shape == (120, 4)
    for block in range(4):  # each blob maps to exactly one cluster
        assert len(set(result.labels[block * 30 : (block + 1) * 30])) == 1
    np.testing.assert_allclose(
        result.d_cos, result.distances.min(axis=1), atol=1e-6
    )
    assert result.embeddings is None


def test_too_few_samples_rejected():
    with pytest.raises(ValueError):
        cluster_embeddings(np.zeros((3, 4), dtype=np.float32), num_clusters=5)


def test_save_and_load_roundtrip(tmp_path):
    result = cluster_embeddings(_blobs(), num_clusters=4, seed=1, keep_embeddings=True)
    ids = [f"s:{i}" for i in range(120)]
    path = save_clustering_result(result, tmp_path / "out" / "c.npz", ids)
    loaded = load_clustering_result(path)
    np.testing.assert_array_equal(loaded.labels, result.labels)
    np.testing.assert_allclose(loaded.d_cos, result.d_cos)
    assert loaded.embeddings is not None
