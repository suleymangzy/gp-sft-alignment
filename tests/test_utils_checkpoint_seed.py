import random

import numpy as np

from src.utils.checkpoint_io import (
    FitnessCache,
    capture_rng_state,
    find_latest_checkpoint,
    jaccard,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
    sha256_of_ids,
)
from src.utils.reproducibility import derive_seed, set_seed


def test_set_seed_is_reproducible():
    set_seed(123)
    first = (random.random(), np.random.rand())
    set_seed(123)
    assert first == (random.random(), np.random.rand())


def test_derive_seed_stable_and_distinct():
    assert derive_seed(1, "gen", 2) == derive_seed(1, "gen", 2)
    assert derive_seed(1, "generation_1") != derive_seed(1, "generation_2")


def test_checkpoint_roundtrip_and_latest(tmp_path):
    assert load_checkpoint(tmp_path) is None
    save_checkpoint(tmp_path, 1, {"population": ["x"]})
    save_checkpoint(tmp_path, 10, {"population": ["y"], "fitness": [[0.1, 0.2]]})
    assert find_latest_checkpoint(tmp_path).name == "gen_0010.json"
    state = load_checkpoint(tmp_path)
    assert state["generation"] == 10 and state["population"] == ["y"]
    assert load_checkpoint(tmp_path, generation=1)["population"] == ["x"]
    assert not list(tmp_path.glob("*.tmp"))


def test_resume_restores_rng_stream(tmp_path):
    set_seed(5)
    save_checkpoint(tmp_path, 0, {})
    expected = (random.random(), np.random.rand())
    random.random(), np.random.rand()  # advance past the checkpoint
    load_checkpoint(tmp_path)
    assert (random.random(), np.random.rand()) == expected


def test_rng_state_is_json_serializable():
    import json

    state = capture_rng_state()
    restore_rng_state(json.loads(json.dumps(state)))


def test_hash_is_order_independent():
    assert sha256_of_ids([3, 1, 2]) == sha256_of_ids(["2", "1", "3", 3])


def test_jaccard():
    assert jaccard(frozenset({1, 2}), frozenset({2, 3})) == 1 / 3
    assert jaccard(frozenset(), frozenset()) == 1.0


def test_fitness_cache_exact_and_jaccard_hits(tmp_path):
    cache = FitnessCache(threshold=0.95)
    base = list(range(100))
    cache.store(base, {"score": 0.5})

    exact = cache.lookup(reversed(base))
    assert exact.exact and exact.fitness == {"score": 0.5}

    near = cache.lookup(base[:-2] + [1000])  # 98/102 ~= 0.961
    assert near is not None and not near.exact and near.similarity > 0.95

    assert cache.lookup(base[:90] + list(range(2000, 2010))) is None  # 90/110


def test_fitness_cache_persistence(tmp_path):
    cache = FitnessCache(0.9)
    cache.store([1, 2, 3], {"a": 1.0})
    path = tmp_path / "cache.json"
    cache.save(path)
    loaded = FitnessCache.load(path)
    assert len(loaded) == 1 and loaded.threshold == 0.9
    assert loaded.lookup([3, 2, 1]).fitness == {"a": 1.0}
    assert len(FitnessCache.load(tmp_path / "missing.json", 0.8)) == 0
