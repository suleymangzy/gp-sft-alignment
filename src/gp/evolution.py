"""Main GP loop: evolve scoring functions that pick 1,000 SFT samples.

Each individual is a scoring function ``f(x)`` over the six normalized
features. Its phenotype is the **20 x 50 stratified selection**: the 50
highest-scoring samples of every one of the 20 K-Means clusters (= 1,000).

Pipeline per generation: build selections -> exact (SHA-256) / near-duplicate
(Jaccard >= 0.95) cache lookup -> multi-fidelity proxy evaluation of what is
left -> checkpoint -> Double epsilon-Lexicase parent selection, elitism (2),
subtree crossover / point / hoist mutation.

Outputs (final): ``f_gp_star.json``, ``d_gp_1k.parquet`` (stratified),
``d_gp_top1k.parquet`` (global top-1k, ablation), Pareto front and history.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from deap import gp

from src.gp.operators import OperatorRates, vary
from src.gp.primitives import (
    GPIndividual,
    canonical_string,
    evaluate_tree,
    make_pset,
    simplify,
    tokens_to_tree,
    tree_to_tokens,
)
from src.gp.proxy_evaluator import STAGE_B, CandidateResult, ProxyEvaluator
from src.gp.selection import double_epsilon_lexicase, select_knee
from src.utils.checkpoint_io import (
    FitnessCache,
    add_resume_argument,
    jaccard,
    load_checkpoint,
    save_checkpoint,
)

CACHE_FILENAME = "fitness_cache.json"


@dataclass
class GPSettings:
    """GP hyperparameters (mirrors the ``gp`` section of ``config.yaml``)."""

    population_size: int = 24
    generations: int = 10
    init_max_depth: int = 4
    max_depth: int = 6
    elitism: int = 2
    p_crossover: float = 0.7
    p_point_mutation: float = 0.2
    p_hoist_mutation: float = 0.1
    jaccard_threshold: float = 0.95
    num_clusters: int = 20
    per_cluster: int = 50
    simplify_offspring: bool = True
    hoist_sample_size: int = 2000
    knee_tolerance: float = 0.01
    seed: int = 42

    @classmethod
    def from_config(cls, config: Any) -> GPSettings:
        """Read settings from a :class:`~src.utils.config_loader.ConfigLoader`."""
        gp_cfg = config.section("gp")
        pre = config.section("preprocessing")
        return cls(
            population_size=int(gp_cfg["population_size"]),
            generations=int(gp_cfg["generations"]),
            init_max_depth=int(gp_cfg["init_max_depth"]),
            max_depth=int(gp_cfg["max_depth"]),
            elitism=int(gp_cfg["elitism"]),
            p_crossover=float(gp_cfg["p_crossover"]),
            p_point_mutation=float(gp_cfg["p_point_mutation"]),
            p_hoist_mutation=float(gp_cfg["p_hoist_mutation"]),
            jaccard_threshold=float(gp_cfg["jaccard_cache_threshold"]),
            num_clusters=int(pre["num_clusters"]),
            per_cluster=int(pre["top_k_per_cluster"]),
            simplify_offspring=bool(gp_cfg.get("simplify_offspring", True)),
            hoist_sample_size=int(gp_cfg.get("hoist_sample_size", 2000)),
            knee_tolerance=float(gp_cfg.get("knee_tolerance", 0.01)),
            seed=int(config.seed),
        )


def stratified_select(
    scores: np.ndarray,
    labels: np.ndarray,
    num_clusters: int = 20,
    per_cluster: int = 50,
) -> np.ndarray:
    """Top-``per_cluster`` samples by score from every cluster.

    Clusters smaller than ``per_cluster`` contribute all their members; the
    resulting deficit is filled with the highest-scoring unselected samples so
    that exactly ``num_clusters * per_cluster`` indices are returned.

    Returns:
        Sorted array of sample indices.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    target = num_clusters * per_cluster
    if len(scores) < target:
        raise ValueError(f"Need at least {target} samples, got {len(scores)}")
    chosen: list[int] = []
    for cluster in range(num_clusters):
        members = np.flatnonzero(labels == cluster)
        order = members[np.argsort(-scores[members], kind="stable")]
        chosen.extend(order[:per_cluster].tolist())
    if len(chosen) < target:
        taken = np.zeros(len(scores), dtype=bool)
        taken[chosen] = True
        rest = np.flatnonzero(~taken)
        rest = rest[np.argsort(-scores[rest], kind="stable")]
        chosen.extend(rest[: target - len(chosen)].tolist())
    return np.sort(np.asarray(chosen, dtype=int))


def top_k_global(scores: np.ndarray, k: int = 1000) -> np.ndarray:
    """Global top-``k`` by score (ablation D_GP-Top1k), sorted indices."""
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    return np.sort(order[:k])


def _result_to_dict(result: CandidateResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "stage": result.stage,
        "loss_a": result.loss_a,
        "category_losses": result.category_losses,
    }


def _result_from_dict(data: dict[str, Any] | None) -> CandidateResult | None:
    return None if data is None else CandidateResult(**data)


class GPEvolution:
    """Evolutionary loop with checkpointing, caching and elitism.

    Args:
        settings: GP hyperparameters.
        evaluator: Proxy evaluator (anything with ``evaluate_population``).
        ids: Pool sample ids, aligned with ``features``/``labels``.
        features: ``(N, 6)`` normalized feature matrix.
        labels: ``(N,)`` K-Means cluster labels.
        checkpoint_dir: Where ``gen_XXXX.json`` and the cache are stored.
        log: Optional callback for progress messages.
    """

    def __init__(
        self,
        settings: GPSettings,
        evaluator: ProxyEvaluator,
        ids: Sequence[str],
        features: np.ndarray,
        labels: np.ndarray,
        checkpoint_dir: str | Path,
        log: Callable[[str], None] | None = print,
    ) -> None:
        """Set up the primitive set, caches and state."""
        self.s = settings
        self.evaluator = evaluator
        self.ids = np.asarray([str(i) for i in ids])
        self.X = np.asarray(features, dtype=np.float64)
        self.labels = np.asarray(labels)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log = log or (lambda _msg: None)
        self.pset = make_pset()
        self.rates = OperatorRates(
            settings.p_crossover, settings.p_point_mutation, settings.p_hoist_mutation
        )
        self.cache = FitnessCache.load(
            self.checkpoint_dir / CACHE_FILENAME, settings.jaccard_threshold
        )
        self.population: list[GPIndividual] = []
        self.archive: dict[str, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []

    # ---- phenotype -------------------------------------------------------
    def select_samples(self, tree: GPIndividual) -> np.ndarray:
        """20 x 50 stratified selection of a tree (indices into the pool)."""
        return stratified_select(
            evaluate_tree(tree, self.X),
            self.labels,
            self.s.num_clusters,
            self.s.per_cluster,
        )

    # ---- population handling --------------------------------------------
    def init_population(self) -> list[GPIndividual]:
        """Ramped half-and-half initialisation (depth 1..init_max_depth)."""
        return [
            GPIndividual(gp.genHalfAndHalf(self.pset, 1, self.s.init_max_depth))
            for _ in range(self.s.population_size)
        ]

    def evaluate(self, population: list[GPIndividual]) -> dict[str, int]:
        """Evaluate every individual without a result (cache, then proxy)."""
        stats = {"evaluated": 0, "cache_hits": 0, "followers": 0}
        leaders: list[tuple[int, frozenset[str], np.ndarray]] = []
        followers: list[tuple[int, int]] = []  # (individual, leader position)

        for idx, tree in enumerate(population):
            if tree.result is not None:
                continue
            selection = self.select_samples(tree)
            selected_ids = self.ids[selection]
            hit = self.cache.lookup(selected_ids)
            if hit is not None:
                tree.result = CandidateResult.from_flat(hit.fitness)
                stats["cache_hits"] += 1
                continue
            id_set = frozenset(selected_ids.tolist())
            match = next(
                (
                    pos
                    for pos, (_, other, _) in enumerate(leaders)
                    if jaccard(id_set, other) >= self.s.jaccard_threshold
                ),
                None,
            )
            if match is not None:
                followers.append((idx, match))
                stats["followers"] += 1
            else:
                leaders.append((idx, id_set, selection))

        if leaders:
            results = self.evaluator.evaluate_population(
                [sel.tolist() for _, _, sel in leaders]
            )
            stats["evaluated"] = len(leaders)
            for (idx, id_set, _), result in zip(leaders, results):
                population[idx].result = result
                if result.stage == STAGE_B:
                    self.cache.store(id_set, result.to_flat())
        for idx, pos in followers:
            population[idx].result = population[leaders[pos][0]].result
        return stats

    def _update_archive(self, population: list[GPIndividual], generation: int) -> None:
        """Archive fully evaluated (stage-B) trees by canonical form."""
        for tree in population:
            result = tree.result
            if result is None or result.stage != STAGE_B:
                continue
            small = simplify(tree, self.pset)
            key = canonical_string(small)
            entry = self.archive.get(key)
            if entry is None or result.mean_loss < entry["mean_loss"]:
                self.archive[key] = {
                    "tokens": tree_to_tokens(small),
                    "mean_loss": result.mean_loss,
                    "size": len(small),
                    "category_losses": result.category_losses,
                    "generation": generation,
                }

    @staticmethod
    def _rank_key(tree: GPIndividual) -> tuple[float, int]:
        assert tree.result is not None
        return tree.result.mean_loss, len(tree)

    def next_generation(self, population: list[GPIndividual]) -> list[GPIndividual]:
        """Elites + offspring of Double epsilon-Lexicase parents."""
        elites = sorted(population, key=self._rank_key)[: self.s.elitism]
        n_offspring = self.s.population_size - len(elites)
        losses = np.array([t.result.category_losses for t in population])  # type: ignore[union-attr]
        sizes = [len(t) for t in population]
        parents = [
            population[double_epsilon_lexicase(losses, sizes)]
            for _ in range(n_offspring)
        ]
        children = vary(
            population,
            parents,
            self.pset,
            self.X,
            self.rates,
            self.s.max_depth,
            n_offspring,
            hoist_sample_size=self.s.hoist_sample_size,
        )
        if self.s.simplify_offspring:
            children = [simplify(child, self.pset) for child in children]
        survivors = []
        for elite in elites:
            clone = elite.__class__(elite)
            clone.result = elite.result
            survivors.append(clone)
        return survivors + children

    # ---- persistence ------------------------------------------------------
    def _save(self, generation: int) -> None:
        self.cache.save(self.checkpoint_dir / CACHE_FILENAME)
        save_checkpoint(
            self.checkpoint_dir,
            generation,
            {
                "population": [
                    {
                        "tokens": tree_to_tokens(t),
                        "result": _result_to_dict(t.result),
                    }
                    for t in self.population
                ],
                "archive": self.archive,
                "history": self.history,
            },
        )

    def _restore(self, state: dict[str, Any]) -> None:
        self.population = []
        for item in state["population"]:
            tree = tokens_to_tree(item["tokens"], self.pset)
            tree.result = _result_from_dict(item["result"])
            self.population.append(tree)
        self.archive = state["archive"]
        self.history = state["history"]

    # ---- main loop ----------------------------------------------------------
    def run(self, resume: bool = False) -> dict[str, Any]:
        """Run (or resume) the evolution and return the final artefacts."""
        start = 0
        if resume:
            state = load_checkpoint(self.checkpoint_dir)
            if state is not None:
                self._restore(state)
                start = int(state["generation"]) + 1
                self.log(f"[resume] gen {state['generation']} yüklendi")
        if start == 0:
            self.population = self.init_population()

        for generation in range(start, self.s.generations):
            if generation > 0:
                self.population = self.next_generation(self.population)
            stats = self.evaluate(self.population)
            self._update_archive(self.population, generation)
            self.history.append(self._history_row(generation, stats))
            self._save(generation)
            row = self.history[-1]
            self.log(
                f"[gen {generation}] best={row['best_mean_loss']:.4f} "
                f"size={row['best_size']} eval={stats['evaluated']} "
                f"cache={stats['cache_hits']} dup={stats['followers']}"
            )
        return self.finalize()

    def _history_row(self, generation: int, stats: dict[str, int]) -> dict[str, Any]:
        best = min(self.population, key=self._rank_key)
        means = [t.result.mean_loss for t in self.population]  # type: ignore[union-attr]
        return {
            "generation": generation,
            "best_mean_loss": best.result.mean_loss,  # type: ignore[union-attr]
            "best_size": len(best),
            "avg_mean_loss": float(np.mean(means)),
            "avg_size": float(np.mean([len(t) for t in self.population])),
            "n_evaluated": stats["evaluated"],
            "n_cache_hits": stats["cache_hits"],
            "n_duplicates": stats["followers"],
        }

    def finalize(self) -> dict[str, Any]:
        """Pareto front + knee point (f_GP*) and the final data subsets."""
        if not self.archive:
            raise RuntimeError("No fully evaluated individual to finalize")
        entries = sorted(
            self.archive.values(), key=lambda e: (e["mean_loss"], e["size"])
        )
        knee, front = select_knee(
            [e["mean_loss"] for e in entries],
            [e["size"] for e in entries],
            self.s.knee_tolerance,
        )
        best_tree = tokens_to_tree(entries[knee]["tokens"], self.pset)
        scores = evaluate_tree(best_tree, self.X)
        d_gp = self.ids[
            stratified_select(
                scores, self.labels, self.s.num_clusters, self.s.per_cluster
            )
        ]
        d_top = self.ids[top_k_global(scores, self.s.num_clusters * self.s.per_cluster)]
        return {
            "f_gp_star": {
                "expression": str(best_tree),
                "tokens": entries[knee]["tokens"],
                "mean_loss": entries[knee]["mean_loss"],
                "size": entries[knee]["size"],
                "category_losses": entries[knee]["category_losses"],
            },
            "pareto_front": [entries[i] for i in front],
            "d_gp_1k": d_gp,
            "d_gp_top1k": d_top,
            "scores": scores,
            "history": self.history,
        }

    def save_outputs(
        self, result: dict[str, Any], processed_dir: Path, tables_dir: Path
    ) -> None:
        """Write f_GP*, D_GP-1k, D_GP-Top1k, Pareto front and history."""
        processed_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        (processed_dir / "f_gp_star.json").write_text(
            json.dumps(result["f_gp_star"], indent=2), encoding="utf-8"
        )
        index = {sid: i for i, sid in enumerate(self.ids.tolist())}
        for name, key in (("d_gp_1k", "d_gp_1k"), ("d_gp_top1k", "d_gp_top1k")):
            rows = np.array([index[i] for i in result[key]])
            pd.DataFrame(
                {
                    "id": result[key],
                    "cluster": self.labels[rows],
                    "score": result["scores"][rows],
                }
            ).to_parquet(processed_dir / f"{name}.parquet", index=False)
        pd.DataFrame(
            [
                {
                    "mean_loss": e["mean_loss"],
                    "size": e["size"],
                    "expression": str(tokens_to_tree(e["tokens"], self.pset)),
                }
                for e in result["pareto_front"]
            ]
        ).to_csv(tables_dir / "gp_pareto_front.csv", index=False)
        pd.DataFrame(result["history"]).to_csv(
            tables_dir / "gp_evolution_history.csv", index=False
        )


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: ``python -m src.gp.evolution [--resume]`` (needs GPU + peft)."""
    from src.gp.proxy_evaluator import LoraMicroSFT, ValidationSet
    from src.preprocessing.feature_extraction import FEATURE_NAMES
    from src.utils.config_loader import ConfigLoader
    from src.utils.data_loader import (
        build_candidate_pool,
        load_val_test_splits,
        stratified_val_test_split,
        to_prompt_response,
    )
    from src.utils.reproducibility import set_seed

    parser = argparse.ArgumentParser(description="GP evolution for SFT data selection")
    parser.add_argument("--config", default=None)
    add_resume_argument(parser)
    args = parser.parse_args(argv)

    config = ConfigLoader(args.config)
    config.ensure_dirs()
    set_seed(config.seed)
    settings = GPSettings.from_config(config)

    pool = build_candidate_pool(config).to_pandas()
    feats = pd.read_parquet(config.processed_dir / "features_normalized.parquet")
    with np.load(config.processed_dir / "clustering.npz") as data:
        labels = pd.Series(data["labels"], index=pd.Index(data["ids"].astype(str)))
    pool = pool[pool["id"].isin(feats["id"]) & pool["id"].isin(labels.index)]
    pool = pool.reset_index(drop=True)

    X = feats.set_index("id").loc[pool["id"], list(FEATURE_NAMES)].to_numpy()
    y = labels.loc[pool["id"]].to_numpy()

    val, _ = load_val_test_splits(config)
    val_pairs = to_prompt_response(val, "no_robots")
    val_b = ValidationSet(
        list(zip(val_pairs["prompt"], val_pairs["response"])),
        list(val_pairs["category"]),
    )
    gp_cfg = config.section("gp")
    sub, _ = stratified_val_test_split(
        val_pairs,
        n_val=int(gp_cfg.get("stage_a_val_samples", 50)),
        stratify_col="category",
        seed=config.seed,
    )
    val_a = ValidationSet(
        list(zip(sub["prompt"], sub["response"])), list(sub["category"])
    )

    backend = LoraMicroSFT.from_pretrained(config.get("models", "proxy_model"), gp_cfg)
    evaluator = ProxyEvaluator(
        backend,
        list(zip(pool["prompt"], pool["response"])),
        val_a,
        val_b,
        stage1_steps=int(gp_cfg["multi_fidelity_stage1_steps"]),
        stage2_steps=int(gp_cfg["multi_fidelity_stage2_steps"]),
        keep_ratio=float(gp_cfg["multi_fidelity_keep_ratio"]),
        seed=config.seed,
    )
    evolution = GPEvolution(
        settings, evaluator, pool["id"].tolist(), X, y, config.checkpoints_dir / "gp"
    )
    random.seed(config.seed)
    result = evolution.run(resume=args.resume)
    evolution.save_outputs(result, config.processed_dir, config.tables_dir)
    print(f"f_GP* = {result['f_gp_star']['expression']}")


if __name__ == "__main__":
    main()
