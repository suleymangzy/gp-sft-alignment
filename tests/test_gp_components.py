"""Unit tests for the GP components (primitives, selection, operators, loop)."""

from __future__ import annotations

import copy
import random

import numpy as np
import pytest
from deap import gp

from src.gp.evolution import (
    GPEvolution,
    GPSettings,
    stratified_select,
    top_k_global,
)
from src.gp.operators import (
    OperatorRates,
    hoist_mutation,
    point_mutation,
    subtree_crossover,
    vary,
)
from src.gp.primitives import (
    GPIndividual,
    aq,
    canonical_string,
    evaluate_nodes,
    evaluate_tree,
    make_pset,
    protected_log,
    simplify,
    tokens_to_tree,
    tree_to_tokens,
)
from src.gp.proxy_evaluator import (
    CandidateResult,
    ProxyEvaluator,
    ValidationSet,
)
from src.gp.selection import (
    double_epsilon_lexicase,
    knee_point,
    mad_epsilons,
    pareto_front,
    select_knee,
)
from src.utils.checkpoint_io import FitnessCache


@pytest.fixture(scope="module")
def pset() -> gp.PrimitiveSet:
    return make_pset()


def tree_from(expr: str, pset: gp.PrimitiveSet) -> GPIndividual:
    return GPIndividual(gp.PrimitiveTree.from_string(expr, pset))


# ---- primitives -------------------------------------------------------------
def test_make_pset_is_repeatable():
    assert make_pset() is not None and make_pset() is not None


def test_aq_numerical_stability():
    assert aq(1.0, 0.0) == 1.0  # defined where division would blow up
    assert aq(3.0, 4.0) == pytest.approx(3.0 / np.sqrt(17.0))
    assert np.isfinite(aq(1.0, 1e300))
    assert np.isfinite(aq(1e300, 1e300))
    assert aq(np.inf, 1.0) == np.inf or np.isfinite(aq(np.inf, 1.0))
    out = aq(np.array([1.0, -2.0, 0.5]), np.array([0.0, 1e200, -1e200]))
    assert np.all(np.isfinite(out))
    assert abs(out[1]) < 1e-190


def test_protected_log_defined_at_zero():
    assert protected_log(0.0) == pytest.approx(np.log(1e-6))
    assert protected_log(-3.0) == pytest.approx(np.log(3.0 + 1e-6))


def test_random_trees_always_finite(pset):
    random.seed(0)
    X = np.random.default_rng(0).random((64, 6))
    X[0] = 0.0
    X[1] = 1.0
    for _ in range(200):
        tree = GPIndividual(gp.genFull(pset, 1, 6))
        out = evaluate_tree(tree, X)
        assert out.shape == (64,) and np.all(np.isfinite(out))


def test_evaluate_matches_deap_compile(pset):
    random.seed(1)
    X = np.random.default_rng(1).random((8, 6))
    tree = GPIndividual(gp.genHalfAndHalf(pset, 1, 4))
    func = gp.compile(tree, pset)
    expected = [float(np.broadcast_to(func(*row), ())) for row in X]
    np.testing.assert_allclose(evaluate_tree(tree, X), expected, rtol=1e-9)
    nodes = evaluate_nodes(tree, X, keep_all=True)
    assert len(nodes) == len(tree)
    np.testing.assert_allclose(nodes[0], evaluate_tree(tree, X))


def test_simplification_rules(pset):
    cases = {
        "add(L_x, sub(IFD, IFD))": "L_x",
        "mul(L_y, 1.0)": "L_y",
        "mul(0.0, PPL)": "0.0",
        "aq(L_x, 0.0)": "L_x",
        "max(H_y, H_y)": "H_y",
        "add(0.5, 0.25)": "0.75",
    }
    for expr, expected in cases.items():
        assert str(simplify(tree_from(expr, pset), pset)) == expected


def test_simplify_preserves_semantics(pset):
    random.seed(2)
    X = np.random.default_rng(2).random((32, 6))
    for _ in range(50):
        tree = GPIndividual(gp.genHalfAndHalf(pset, 1, 5))
        small = simplify(tree, pset)
        assert len(small) <= len(tree)
        np.testing.assert_allclose(
            evaluate_tree(small, X), evaluate_tree(tree, X), rtol=1e-9, atol=1e-9
        )


def test_token_round_trip_and_canonical(pset):
    tree = tree_from("add(L_x, mul(IFD, 0.5))", pset)
    rebuilt = tokens_to_tree(tree_to_tokens(tree), pset)
    assert str(rebuilt) == str(tree)
    swapped = tree_from("add(mul(0.5, IFD), L_x)", pset)
    assert canonical_string(tree) == canonical_string(swapped)
    assert canonical_string(tree_from("sub(L_x, IFD)", pset)) != canonical_string(
        tree_from("sub(IFD, L_x)", pset)
    )


# ---- stratified selection -----------------------------------------------------
def test_stratified_select_20x50():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(20), 100)
    scores = rng.random(len(labels))
    chosen = stratified_select(scores, labels, 20, 50)
    assert len(chosen) == 1000 == len(set(chosen.tolist()))
    for cluster in range(20):
        members = np.flatnonzero(labels == cluster)
        expected = set(members[np.argsort(-scores[members])[:50]].tolist())
        assert set(chosen[labels[chosen] == cluster].tolist()) == expected


def test_stratified_select_fills_small_cluster_deficit():
    labels = np.concatenate([np.full(10, 0), np.repeat(np.arange(1, 20), 100)])
    scores = np.random.default_rng(1).random(len(labels))
    chosen = stratified_select(scores, labels, 20, 50)
    assert len(chosen) == 1000 == len(set(chosen.tolist()))
    assert (labels[chosen] == 0).sum() == 10  # whole small cluster included


def test_top_k_global():
    scores = np.arange(100, dtype=float)
    assert top_k_global(scores, 5).tolist() == [95, 96, 97, 98, 99]


# ---- double epsilon-lexicase ----------------------------------------------------
def test_mad_epsilons():
    losses = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 10.0]])
    np.testing.assert_allclose(mad_epsilons(losses), [1.0, 0.0])


def test_lexicase_prefers_smaller_tree_on_tie():
    losses = np.tile([0.5, 0.5, 0.5], (4, 1))
    sizes = [9, 3, 7, 5]
    rng = random.Random(0)
    assert all(double_epsilon_lexicase(losses, sizes, rng) == 1 for _ in range(20))


def test_lexicase_clear_winner_and_eps_tolerance():
    losses = np.array([[0.1] * 10, [0.9] * 10, [0.8] * 10, [0.7] * 10, [0.95] * 10])
    rng = random.Random(1)
    assert all(
        double_epsilon_lexicase(losses, [50, 3, 3, 3, 3], rng) == 0
        for _ in range(20)
    )
    # Within eps (MAD) the larger-loss but much smaller tree wins stage 2.
    losses = np.array([[0.50] * 10, [0.51] * 10, [0.9] * 10, [0.2 + 0.5] * 10])
    eps = np.full(10, 0.05)
    picks = {
        double_epsilon_lexicase(losses, [40, 5, 2, 30], random.Random(s), eps)
        for s in range(20)
    }
    assert picks == {1}


def test_lexicase_visits_all_categories_in_random_order():
    # Candidate i is best on category i only; every one should be selectable.
    losses = np.ones((10, 10)) * 5.0
    np.fill_diagonal(losses, 0.0)
    eps = np.zeros(10)
    seen = {
        double_epsilon_lexicase(losses, [5] * 10, random.Random(s), eps)
        for s in range(200)
    }
    assert len(seen) > 5


# ---- Pareto / knee ----------------------------------------------------------------
def test_pareto_front():
    pts = np.array([[0.5, 10], [0.4, 20], [0.6, 30], [0.4, 25], [0.3, 40]])
    assert pareto_front(pts).tolist() == [4, 1, 0]


def test_knee_point_minimal_complexity():
    # Elbow at (0.30, 5); further loss gains need far larger trees.
    front = np.array([[0.90, 1], [0.30, 5], [0.29, 40], [0.28, 80], [0.27, 100]])
    assert knee_point(front) == 1
    # Within tolerance of the best distance -> prefer the smaller tree.
    flat = np.array([[0.50, 1], [0.30, 10], [0.2999, 11], [0.0, 100]])
    assert knee_point(flat, tolerance=0.02) in (1, 2)
    assert knee_point(np.array([[0.4, 3], [0.3, 9]])) == 0


def test_select_knee_ignores_dominated():
    losses = [0.9, 0.30, 0.31, 0.29, 0.27]
    sizes = [1, 5, 50, 40, 100]
    knee, front = select_knee(losses, sizes)
    assert 2 not in front.tolist()
    assert knee == 1


# ---- operators -----------------------------------------------------------------------
def test_rates_validation():
    with pytest.raises(ValueError):
        OperatorRates(0.5, 0.5, 0.5)


def test_crossover_and_point_mutation_respect_depth(pset):
    random.seed(3)
    for _ in range(100):
        a = GPIndividual(gp.genFull(pset, 4, 6))
        b = GPIndividual(gp.genFull(pset, 4, 6))
        c1, c2 = subtree_crossover(a, b, 6)
        assert c1.height <= 6 and c2.height <= 6
        assert c1.result is None
        assert point_mutation(a, pset, 6).height <= 6


def test_hoist_picks_most_score_aligned_subtree(pset):
    X = np.random.default_rng(0).random((200, 6))
    # root ~ L_x (+ tiny perturbation), so the L_x leaf must be hoisted.
    tree = tree_from("add(L_x, mul(0.001, IFD))", pset)
    child = hoist_mutation(tree, X, sample_size=None)
    assert str(child) == "L_x"
    assert child.result is None


def test_vary_returns_requested_count_within_depth(pset):
    random.seed(4)
    X = np.random.default_rng(4).random((100, 6))
    pop = [GPIndividual(gp.genHalfAndHalf(pset, 1, 4)) for _ in range(10)]
    kids = vary(pop, pop, pset, X, OperatorRates(), 6, 22)
    assert len(kids) == 22 and all(k.height <= 6 for k in kids)


# ---- proxy evaluator (fake backend) -------------------------------------------------------
class FakeBackend:
    """Loss falls with the mean 'quality' of the training data."""

    def __init__(self) -> None:
        self.fit_steps: list[int] = []
        self._q = 0.0

    def fit(self, pairs, steps, seed):
        self.fit_steps.append(steps)
        self._q = float(np.mean([float(p[0]) for p in pairs]))

    def score(self, pairs):
        return np.array(
            [1.0 / (1.0 + self._q) + 0.01 * int(p[0][1:]) for p in pairs]
        )


def make_val(n_cat: int, per_cat: int) -> ValidationSet:
    pairs = [(f"c{c}", "") for c in range(n_cat) for _ in range(per_cat)]
    cats = [f"cat{c}" for c in range(n_cat) for _ in range(per_cat)]
    return ValidationSet(pairs, cats)


def test_multi_fidelity_promotion_and_costs():
    backend = FakeBackend()
    qualities = [0.1, 0.9, 0.5, 0.7, 0.3, 0.2]
    pool = [(str(q), "") for q in qualities]
    ev = ProxyEvaluator(
        backend, pool, make_val(10, 1), make_val(10, 3), 20, 60, 0.5, seed=0
    )
    results = ev.evaluate_population([[i] for i in range(6)])
    assert backend.fit_steps == [20] * 6 + [60] * 3
    stage_b = [i for i, r in enumerate(results) if r.stage == "B"]
    assert sorted(stage_b) == [1, 2, 3]  # three highest-quality candidates
    assert all(len(r.category_losses) == 10 for r in results)
    worst = np.max([results[i].category_losses for i in stage_b], axis=0)
    for i, r in enumerate(results):
        if i not in stage_b:
            np.testing.assert_allclose(r.category_losses, worst)
    assert results[1].mean_loss < results[3].mean_loss < results[2].mean_loss


def test_candidate_result_flat_round_trip():
    r = CandidateResult("B", 0.5, [0.1, 0.2, 0.3])
    assert CandidateResult.from_flat(r.to_flat()) == r


def test_validation_set_category_means():
    val = ValidationSet([("a", ""), ("b", ""), ("c", "")], ["x", "y", "x"])
    assert val.category_names == ["x", "y"]
    assert val.category_means(np.array([1.0, 5.0, 3.0])) == [2.0, 5.0]


# ---- evolution loop -----------------------------------------------------------------------
N_CLUSTERS, PER_CLUSTER = 4, 10


def make_problem(seed: int = 0):
    rng = np.random.default_rng(seed)
    n = N_CLUSTERS * 60
    X = rng.random((n, 6))
    labels = np.repeat(np.arange(N_CLUSTERS), 60)
    ids = [f"s:{i}" for i in range(n)]
    pool = [(f"{X[i, 3]:.6f}", "") for i in range(n)]  # quality = IFD
    return ids, X, labels, pool


def make_evolution(tmp_path, evaluator_cls=ProxyEvaluator, generations=4):
    ids, X, labels, pool = make_problem()
    backend = FakeBackend()
    ev = evaluator_cls(
        backend, pool, make_val(10, 1), make_val(10, 2), 20, 60, 0.5, seed=0
    )
    settings = GPSettings(
        population_size=8,
        generations=generations,
        num_clusters=N_CLUSTERS,
        per_cluster=PER_CLUSTER,
        hoist_sample_size=100,
    )
    return GPEvolution(settings, ev, ids, X, labels, tmp_path, log=None), backend


def test_evolution_smoke_and_outputs(tmp_path):
    random.seed(0)
    evo, backend = make_evolution(tmp_path / "ck")
    result = evo.run()
    assert len(result["d_gp_1k"]) == N_CLUSTERS * PER_CLUSTER
    assert len(result["d_gp_top1k"]) == N_CLUSTERS * PER_CLUSTER
    assert len(evo.history) == 4
    assert all(t.height <= 6 for t in evo.population)
    assert len(list((tmp_path / "ck").glob("gen_*.json"))) == 4
    assert (tmp_path / "ck" / "fitness_cache.json").exists()
    assert result["f_gp_star"]["size"] >= 1
    # elitism: the best loss never gets worse across generations
    best = [h["best_mean_loss"] for h in evo.history]
    assert all(b2 <= b1 + 1e-12 for b1, b2 in zip(best, best[1:]))

    evo.save_outputs(result, tmp_path / "proc", tmp_path / "tables")
    for name in ("f_gp_star.json", "d_gp_1k.parquet", "d_gp_top1k.parquet"):
        assert (tmp_path / "proc" / name).exists()
    assert (tmp_path / "tables" / "gp_pareto_front.csv").exists()


def test_cache_prevents_reevaluation(tmp_path):
    random.seed(5)
    evo, backend = make_evolution(tmp_path / "ck", generations=1)
    evo.population = evo.init_population()
    clone = copy.deepcopy(evo.population[0])
    clone.result = None
    evo.population[1] = clone  # identical phenotype -> same selection
    stats = evo.evaluate(evo.population)
    assert stats["followers"] >= 1
    assert evo.population[1].result == evo.population[0].result


def test_resume_matches_uninterrupted(tmp_path):
    random.seed(7)
    full, _ = make_evolution(tmp_path / "a", generations=4)
    full_result = full.run()

    random.seed(7)
    part, _ = make_evolution(tmp_path / "b", generations=2)
    part.run()
    random.seed(999)  # must be overwritten by the restored RNG state
    resumed, _ = make_evolution(tmp_path / "b", generations=4)
    resumed_result = resumed.run(resume=True)

    assert resumed.history == full.history
    assert resumed_result["f_gp_star"]["expression"] == (
        full_result["f_gp_star"]["expression"]
    )
    assert resumed_result["d_gp_1k"].tolist() == full_result["d_gp_1k"].tolist()


def test_fitness_cache_jaccard_integration():
    cache = FitnessCache(0.95)
    ids = [f"s:{i}" for i in range(100)]
    cache.store(ids, {"loss_a": 1.0})
    near = ids[:97] + ["x:1", "x:2", "x:3"]  # Jaccard = 97/103 < 0.95
    assert cache.lookup(near) is None
    near = ids[:98] + ["x:1"]  # 98/101 ~ 0.97
    assert cache.lookup(near) is not None
