"""Variation operators: subtree crossover, point mutation, semantic hoist.

All operators work on :class:`~src.gp.primitives.GPIndividual`, use the global
``random`` module (so checkpoint RNG restore reproduces runs) and never
return a tree deeper than ``max_depth``.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
from deap import gp

from src.gp.primitives import GPIndividual, evaluate_nodes


@dataclass(frozen=True)
class OperatorRates:
    """Probabilities of the three variation operators (sum to 1)."""

    crossover: float = 0.7
    point_mutation: float = 0.2
    hoist_mutation: float = 0.1

    def __post_init__(self) -> None:
        """Validate that the rates form a distribution."""
        total = self.crossover + self.point_mutation + self.hoist_mutation
        if not np.isclose(total, 1.0):
            raise ValueError(f"Operator rates must sum to 1, got {total}")


def _fresh(tree: GPIndividual) -> GPIndividual:
    """Deep copy with the cached evaluation cleared."""
    child = copy.deepcopy(tree)
    child.result = None
    return child


def subtree_crossover(
    parent1: GPIndividual,
    parent2: GPIndividual,
    max_depth: int = 6,
    attempts: int = 5,
) -> tuple[GPIndividual, GPIndividual]:
    """One-point subtree crossover with a depth ceiling.

    Over-deep children are retried up to ``attempts`` times and finally
    replaced by a copy of their parent.
    """
    for _ in range(attempts):
        child1, child2 = _fresh(parent1), _fresh(parent2)
        if len(child1) < 2 or len(child2) < 2:
            break
        child1, child2 = gp.cxOnePoint(child1, child2)
        if child1.height <= max_depth and child2.height <= max_depth:
            child1.result = child2.result = None
            return child1, child2
    return _fresh(parent1), _fresh(parent2)


def point_mutation(
    individual: GPIndividual, pset: gp.PrimitiveSet, max_depth: int = 6
) -> GPIndividual:
    """Replace one random node by a same-arity primitive / terminal."""
    child = _fresh(individual)
    (child,) = gp.mutNodeReplacement(child, pset)
    child.result = None
    return child if child.height <= max_depth else _fresh(individual)


def hoist_mutation(
    individual: GPIndividual,
    X: np.ndarray,
    center: bool = False,
    sample_size: int | None = 2000,
) -> GPIndividual:
    """Semantic hoist: the most score-aligned sub-tree becomes the new root.

    Every proper sub-tree is evaluated on ``X``; its output vector is compared
    with the whole tree's score distribution by cosine similarity (Pearson if
    ``center``). The best-aligned sub-tree wins; ties go to the smaller one.
    """
    if len(individual) < 3:
        return _fresh(individual)
    if sample_size and X.shape[0] > sample_size:
        idx = np.random.default_rng(random.getrandbits(32)).choice(
            X.shape[0], sample_size, replace=False
        )
        X = X[idx]
    outputs = evaluate_nodes(individual, X, keep_all=True)
    root = np.asarray(outputs[0], dtype=np.float64)
    if center:
        root = root - root.mean()
    root_norm = np.linalg.norm(root)

    best_i, best_sim, best_size = 1, -np.inf, len(individual)
    for i in range(1, len(individual)):
        out = np.asarray(outputs[i], dtype=np.float64)
        if center:
            out = out - out.mean()
        denom = root_norm * np.linalg.norm(out)
        sim = float(out @ root / denom) if denom > 0 else 0.0
        sl = individual.searchSubtree(i)
        size = sl.stop - sl.start
        if sim > best_sim + 1e-12 or (
            abs(sim - best_sim) <= 1e-12 and size < best_size
        ):
            best_i, best_sim, best_size = i, sim, size
    child = individual.__class__(individual[individual.searchSubtree(best_i)])
    child.result = None
    return child


def vary(
    population: list[GPIndividual],
    parents: list[GPIndividual],
    pset: gp.PrimitiveSet,
    X: np.ndarray,
    rates: OperatorRates,
    max_depth: int,
    n_offspring: int,
    hoist_center: bool = False,
    hoist_sample_size: int | None = 2000,
) -> list[GPIndividual]:
    """Produce ``n_offspring`` children from ``parents``.

    One operator is drawn per offspring with probabilities ``rates``;
    crossover consumes two parents and yields up to two children.
    """
    del population
    offspring: list[GPIndividual] = []
    while len(offspring) < n_offspring:
        draw = random.random()
        if draw < rates.crossover:
            p1, p2 = random.sample(parents, 2) if len(parents) > 1 else (
                parents[0], parents[0]
            )
            offspring.extend(subtree_crossover(p1, p2, max_depth))
        elif draw < rates.crossover + rates.point_mutation:
            offspring.append(point_mutation(random.choice(parents), pset, max_depth))
        else:
            offspring.append(
                hoist_mutation(
                    random.choice(parents), X, hoist_center, hoist_sample_size
                )
            )
    return offspring[:n_offspring]
