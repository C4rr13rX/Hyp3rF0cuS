"""Mixed-objective, bounded black-box optimization with paired feedback."""

from dataclasses import dataclass
from math import isfinite
import numpy as np
from .wizard import query


@dataclass(frozen=True)
class Metric:
    scale: float = 1.0
    weight: float = 1.0
    maximize: bool = False
    limit: float | None = None
    unit: str = ""

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.scale, self.weight)):
            raise ValueError("Positive finite scales and weights required")
        if self.limit is not None and not isfinite(self.limit):
            raise ValueError("Nonfinite limit")


class Objective:
    """Sort feasible results first, then by weighted scaled loss."""

    def __init__(self, metrics):
        if not metrics:
            raise ValueError("Missing metrics")
        self.metrics = dict(metrics)
        self.weights = np.array([m.weight for m in metrics.values()], float)
        self.weights /= self.weights.sum()

    def vector(self, row):
        if row.keys() != self.metrics.keys():
            raise ValueError("Metric names differ")
        x = np.array(
            [
                (-1 if m.maximize else 1) * row[k] / m.scale
                for k, m in self.metrics.items()
            ],
            float,
        )
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("Nonfinite or nonscalar measurement")
        return x

    def rank(self, row):
        x = self.vector(row)
        excess = sum(
            max(0.0, v - (-1 if m.maximize else 1) * m.limit / m.scale)
            for v, m in zip(x, self.metrics.values())
            if m.limit is not None
        )
        return float(excess), float(x @ self.weights)

    def best(self, measurements):
        if not measurements:
            raise ValueError("Empty candidate set")
        return min(measurements, key=lambda k: self.rank(measurements[k]))


def features(pop):
    # Retain main effects for wide problems without a quadratic memory explosion.
    if pop.shape[1] > 24:
        return pop
    a, b = np.triu_indices(pop.shape[1])
    return np.column_stack([pop, pop[:, a] * pop[:, b]])


POOLS = [
    "context",
    "progress",
    "agreement",
    "gap",
    "last",
    "previous",
    "older",
    "choice",
]


def quadratic_move(X, target, center, radius):
    """Fit signed differences and check the most recent quarter before proposing."""
    n = len(center)
    columns = n + n * (n + 1) // 2
    if n > 24 or len(X) < 2 * columns or X.shape[1] != columns:
        return None
    split = 3 * len(X) // 4
    beta, _, rank, _ = np.linalg.lstsq(X[:split], target[:split], rcond=1e-9)
    if rank != columns:
        return None
    for rows in (slice(None, split), slice(split, None)):
        residual = np.linalg.norm(X[rows] @ beta - target[rows])
        if residual >= 1e-7 * np.linalg.norm(target[rows]):
            return None
    upper = np.zeros((n, n))
    upper[np.triu_indices(n)] = beta[n:]
    hessian = upper + upper.T
    curvature = np.linalg.eigvalsh(hessian)
    if curvature[0] <= max(0.0, 1e-9 * curvature[-1]):
        return None
    step = np.linalg.solve(hessian, -beta[:n]) - center
    length = np.linalg.norm(step)
    if not np.isfinite(length) or length < 1e-12:
        return None
    point = np.clip(center + step * min(1.0, radius / length), 0.0, 1.0)
    if np.array_equal(point, center):
        return None
    return point, beta


def _evaluate(points, decode, single, batch):
    inputs = [decode(x) for x in points]
    values = list(batch(inputs)) if batch is not None else [single(x) for x in inputs]
    if len(values) != len(inputs):
        raise ValueError("Batch must return one result per candidate, in order")
    return values


def optimize(
    bounds,
    objective,
    evaluate,
    *,
    preview=None,
    context="default",
    seed=1,
    generations=24,
    population=16,
    brain=None,
    strategy="adaptive",
    evaluate_batch=None,
    preview_batch=None,
    quadratic=False,
    differential=False,
):
    """Minimize a callable over named continuous bounds. Return a JSON-friendly audit."""
    if not bounds or population < 6 or generations < 1:
        raise ValueError("Invalid search dimensions")
    if preview_batch is not None and preview is None:
        raise ValueError("A batch preview requires a preview callback")
    allow_model = (
        quadratic
        and len(bounds) <= 24
        and all(m.limit is None for m in objective.metrics.values())
    )
    if strategy not in ("adaptive", "random", "regression", "preview"):
        raise ValueError("Unknown strategy")
    if strategy == "preview" and not preview:
        raise ValueError("Preview callback required")
    domain = np.array(list(bounds.values()), float)
    if (
        domain.shape != (len(bounds), 2)
        or not np.isfinite(domain).all()
        or np.any(domain[:, 0] >= domain[:, 1])
    ):
        raise ValueError("Expected finite increasing bounds")

    def decode(x):
        return dict(
            zip(bounds, (domain[:, 0] + x * (domain[:, 1] - domain[:, 0])).tolist())
        )

    rng = np.random.default_rng(seed)
    n = len(bounds)
    log = []
    changes = []
    outcomes = []
    memory = []
    donor_rng = np.random.default_rng(seed + 1) if differential else None
    stalls = 0
    best = None
    q = population // 3
    for gen in range(generations):
        key = None
        proposal = None
        if gen == 0 or strategy == "random":
            pop = rng.random((population, n))
            source = "random"
        else:
            scale = max(0.018, 0.24 * (1 - gen / generations))
            a, b = elite[rng.integers(q, size=(2, 4 * population))]
            pool = np.where(rng.random(a.shape) < 0.5, a, b) + rng.normal(
                0, scale, a.shape
            )
            if differential:
                # Keep half the proposals unchanged and use measured elite differences for the rest.
                size = len(pool) // 2
                left = donor_rng.integers(q, size=size)
                right = (left + donor_rng.integers(1, q, size=size)) % q
                scale_d = donor_rng.uniform(0.35, 0.95, (size, 1))
                anchor = elite[donor_rng.integers(max(1, q // 3), size=size)]
                steps = anchor + scale_d * (elite[left] - elite[right])
                pool[:size] = steps + donor_rng.normal(0, 0.0005, steps.shape)
            pool = np.clip(pool, 0, 1)
            # Use a measured elite as the reference for every edit, even a failed edit.
            if changes:
                X, Y = np.vstack(changes[-8:]), np.vstack(outcomes[-8:])
                slope = np.linalg.solve(X.T @ X + 0.01 * np.eye(X.shape[1]), X.T @ Y)
                if allow_model and strategy != "preview":
                    proposal = quadratic_move(X, Y @ objective.weights, elite[0], scale)
                    if proposal is not None:
                        pool[0], coefficients = proposal
                        a[0] = elite[0]
                predicted = (features(pool) - features(a)) @ slope
                projected = predicted + a_values(a, elite, elite_y)
                rank = projected @ objective.weights
                if proposal is not None:
                    rank = features(pool) @ coefficients
                limits = np.array(
                    [
                        (
                            np.inf
                            if m.limit is None
                            else (-1 if m.maximize else 1) * m.limit / m.scale
                        )
                        for m in objective.metrics.values()
                    ]
                )
                regression = np.lexsort(
                    (rank, np.maximum(0, projected - limits).sum(axis=1))
                )
            else:
                regression = rng.permutation(len(pool))
            chosen = regression
            source = "regression" if changes else "explore"
            if preview and strategy != "regression":
                previews = _evaluate(pool, decode, preview, preview_batch)
                coarse = sorted(
                    range(len(pool)), key=lambda i: objective.rank(previews[i])
                )
                if strategy == "preview" or not changes:
                    chosen = coarse
                    source = "preview"
                else:
                    # Reserve both specialists' best proposals. The winner allocates the remaining budget.
                    ri, pi = int(regression[0]), int(coarse[0])
                    key = [
                        str(context),
                        "stalled" if stalls >= 3 else "moving",
                        "same" if ri == pi else "different",
                        "near" if np.linalg.norm(pool[ri] - pool[pi]) < 0.25 else "far",
                        *(["?"] * 3 + memory)[-3:][::-1],
                    ]
                    answer = (
                        query(brain, key, action_pool=len(POOLS))
                        if brain is not None
                        else ""
                    )
                    use_preview = (
                        answer == "Y"
                        if answer
                        else memory[-6:].count("Y") > memory[-6:].count("N")
                    )
                    source = "preview" if use_preview else "regression"
                    order = coarse if use_preview else regression
                    chosen = list(dict.fromkeys([ri, pi, *order]))
                    if ri == pi:
                        key = None
            explore = population // 2 if stalls >= 4 else max(1, population // 5)
            ids = np.asarray(chosen[: population - explore], int)
            pop = np.vstack([pool[ids], rng.random((explore, n))])
            parents = np.vstack([a[ids], np.repeat(elite[:1], explore, axis=0)])
            prior = a_values(parents, elite, elite_y)
        measured = _evaluate(pop, decode, evaluate, evaluate_batch)
        y = np.array([objective.vector(r) for r in measured])
        ranks = [objective.rank(r) for r in measured]
        idx = min(range(population), key=ranks.__getitem__)
        if best is None or ranks[idx] < best["rank"]:
            best = dict(
                rank=ranks[idx],
                parameters=decode(pop[idx]),
                metrics=dict(measured[idx]),
            )
            stalls = 0
        else:
            stalls += 1
        record = dict(
            generation=gen,
            source=source,
            quadratic_proposed=proposal is not None,
            best=best["rank"],
            calls=(gen + 1) * population,
            previews=(
                4 * population * gen
                if preview and strategy in ("preview", "adaptive")
                else 0
            ),
        )
        if gen and strategy != "random":
            changes.append(features(pop) - features(parents))
            outcomes.append(y - prior)
            record.update(edits=(pop - parents).tolist(), effects=outcomes[-1].tolist())
            if key and ranks[0] != ranks[1]:
                label = "Y" if ranks[1] < ranks[0] else "N"
                memory.append(label)
                record["preview_won"] = label == "Y"
                if brain is not None:
                    query(brain, key, label, action_pool=len(POOLS))
            pop = np.vstack([pop, elite])
            y = np.vstack([y, elite_y])
            ranks.extend(elite_ranks)
        keep = sorted(range(len(ranks)), key=ranks.__getitem__)[:q]
        elite, elite_y, elite_ranks = pop[keep], y[keep], [ranks[i] for i in keep]
        log.append(record)
    return dict(best=best, history=log, feasible=best["rank"][0] == 0)


def a_values(parents, elite, y):
    lookup = {tuple(row): v for row, v in zip(elite, y)}
    return np.array([lookup[tuple(row)] for row in parents])
