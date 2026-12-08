"""Selection: Double epsilon-Lexicase and Pareto knee-point extraction.

* **Double epsilon-Lexicase** – stage 1 filters candidates over the 10 task
  categories in random order, keeping those within ``min + eps_j`` where
  ``eps_j`` is the median absolute deviation (MAD) of category ``j``. If more
  than one candidate survives, stage 2 picks the one with the fewest nodes.
* **Pareto knee** – non-dominated front on ``(mean loss, tree size)``; the
  knee is the minimal-complexity point of the front's elbow.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np


def mad_epsilons(losses: np.ndarray) -> np.ndarray:
    """Per-category MAD of a ``(n_candidates, n_categories)`` loss matrix."""
    losses = np.asarray(losses, dtype=np.float64)
    median = np.median(losses, axis=0)
    return np.median(np.abs(losses - median), axis=0)


def double_epsilon_lexicase(
    losses: np.ndarray,
    sizes: Sequence[int],
    rng: random.Random | None = None,
    epsilons: np.ndarray | None = None,
) -> int:
    """Select one candidate index with Double epsilon-Lexicase.

    Args:
        losses: ``(n_candidates, n_categories)`` loss vectors (lower better).
        sizes: Node count ``|T_j|`` of each candidate.
        rng: Random source (global ``random`` module if omitted).
        epsilons: Optional per-category tolerances; defaults to MAD.

    Returns:
        Index of the selected candidate.
    """
    rng = rng or random  # type: ignore[assignment]
    losses = np.asarray(losses, dtype=np.float64)
    n, n_cat = losses.shape
    if n == 0:
        raise ValueError("Empty population")
    eps = mad_epsilons(losses) if epsilons is None else np.asarray(epsilons)

    pool = list(range(n))
    order = list(range(n_cat))
    rng.shuffle(order)  # type: ignore[union-attr]
    for case in order:
        if len(pool) == 1:
            break
        column = losses[pool, case]
        threshold = column.min() + eps[case]
        pool = [idx for idx, value in zip(pool, column) if value <= threshold]

    if len(pool) > 1:
        smallest = min(sizes[i] for i in pool)
        pool = [i for i in pool if sizes[i] == smallest]
    return int(rng.choice(pool))  # type: ignore[union-attr]


def pareto_front(points: np.ndarray) -> np.ndarray:
    """Indices of non-dominated rows (all objectives minimized).

    Duplicated points are all kept. Result is sorted by the first objective.
    """
    points = np.asarray(points, dtype=np.float64)
    keep: list[int] = []
    for i, p in enumerate(points):
        dominated = np.any(
            np.all(points <= p, axis=1) & np.any(points < p, axis=1)
        )
        if not dominated:
            keep.append(i)
    keep.sort(key=lambda i: (points[i, 0], points[i, 1]))
    return np.array(keep, dtype=int)


def knee_point(
    front: np.ndarray, tolerance: float = 0.01
) -> int:
    """Index (into ``front``) of the minimal-complexity knee point.

    Both axes are min-max scaled over the front. The knee maximizes the
    distance ``1 - x - y`` to the line joining the extreme points; candidates
    within ``tolerance`` of the best distance are tied and the one with the
    smallest tree size (second axis) wins. Fronts with <= 2 points return the
    smaller tree.

    Args:
        front: ``(k, 2)`` array of ``(mean loss, tree size)``.
        tolerance: Tie tolerance on the normalized distance.
    """
    front = np.asarray(front, dtype=np.float64)
    if len(front) <= 2:
        return int(np.lexsort((front[:, 0], front[:, 1]))[0])
    span = front.max(axis=0) - front.min(axis=0)
    span[span == 0] = 1.0
    norm = (front - front.min(axis=0)) / span
    dist = 1.0 - norm[:, 0] - norm[:, 1]
    near = np.flatnonzero(dist >= dist.max() - tolerance)
    return int(near[np.lexsort((front[near, 0], front[near, 1]))[0]])


def select_knee(
    mean_losses: Sequence[float],
    sizes: Sequence[int],
    tolerance: float = 0.01,
) -> tuple[int, np.ndarray]:
    """Pareto front + knee over candidates.

    Returns:
        ``(knee_index, front_indices)`` where both index the input sequences.
    """
    points = np.column_stack([mean_losses, sizes]).astype(np.float64)
    front_idx = pareto_front(points)
    knee = knee_point(points[front_idx], tolerance)
    return int(front_idx[knee]), front_idx
