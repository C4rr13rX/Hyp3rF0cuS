"""Similarity-weighted correction of cheap preview errors using completed batches."""

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class ResidualMemory:
    """One instance per task and metric schema. Supply signed, scaled differences."""

    def __init__(self, weights, *, window=32, mode="attention"):
        self.weights = np.asarray(weights, float).copy()
        if (
            self.weights.ndim != 1
            or not len(self.weights)
            or not np.isfinite(self.weights).all()
            or min(self.weights) <= 0
        ):
            raise ValueError("Use finite positive weights")
        if (
            mode not in ("attention", "recent", "uniform", "shuffled")
            or not isinstance(window, int)
            or window < 3
        ):
            raise ValueError("Invalid memory settings")
        self.mode = mode
        self.window = window
        self.past = []
        self.generation = 0
        self.dimension = None
        self.schema = None

    def _inputs(self, edits, forecast, preview, parents, groups):
        x, f, p = [np.asarray(v, dtype=float) for v in (edits, forecast, preview)]
        if (
            x.ndim != 2
            or not x.size
            or (self.dimension is not None and x.shape[1] != self.dimension)
        ):
            raise ValueError("Expected one edit vector per trial with stable width")
        if f.shape != p.shape or p.shape != (len(x), len(self.weights)):
            raise ValueError("Expected one forecast and preview per trial")
        if not all(np.isfinite(v).all() for v in (x, f, p)):
            raise ValueError("Nonfinite input")
        columns = [x, p * 10, f * 5]
        count = 0
        if groups is not None:
            grouped = np.asarray(groups, float)
            if (
                grouped.ndim != 3
                or grouped.shape[0] != len(x)
                or grouped.shape[1] < 2
                or grouped.shape[2] != p.shape[1]
                or not np.isfinite(grouped).all()
            ):
                raise ValueError("Expected finite trial by group by metric previews")
            count = grouped.shape[1]
            if not np.allclose(grouped.mean(1), p, atol=1e-10, rtol=1e-6):
                raise ValueError("Preview must equal the mean of its groups")
            columns.append(3 * (grouped - p[:, None, :]).reshape(len(x), -1))
        if parents is not None:
            base = np.asarray(parents, float)
            if base.shape != x.shape or not np.isfinite(base).all():
                raise ValueError("Expected one starting point per edit")
            a, b = np.triu_indices(x.shape[1])
            end = base + x
            columns.append(0.3 * (end[:, a] * end[:, b] - base[:, a] * base[:, b]))
        schema = (parents is not None, count)
        if self.schema is not None and schema != self.schema:
            raise ValueError("Context schema changed")
        if not all(np.isfinite(v).all() for v in columns):
            raise ValueError("Nonfinite derived feature")
        return (
            np.column_stack(columns),
            np.column_stack((unit(x), unit(p), unit(f))),
            p,
            schema,
        )

    def predict(self, edits, forecast, preview, *, parents=None, groups=None):
        z, queries, p, schema = self._inputs(edits, forecast, preview, parents, groups)
        raw = p @ self.weights
        if len(self.past) < 3:
            return raw
        X, K, y, t = [np.concatenate(col) for col in zip(*self.past)]
        age = self.generation + 1 - t
        # Each head contributes a cosine. A relative age term favors newer evidence.
        if self.mode in ("attention", "shuffled"):
            similarity = queries @ K.T / 3
            if self.mode == "shuffled":
                similarity = similarity[
                    :, np.random.default_rng(102 + self.generation).permutation(len(X))
                ]
            logits = 5 * similarity - age / 16
            weights = np.exp(logits - logits.max(1, keepdims=True))
        elif self.mode == "recent":
            weights = np.broadcast_to(np.exp(-age / 4), (len(z), len(X)))
        else:
            weights = np.ones((len(z), len(X)))
        result = raw.copy()
        for i, w in enumerate(weights):
            weighted = X.T * (w / w.sum())
            coefficient = np.linalg.solve(
                weighted @ X + 0.00015 * np.eye(X.shape[1]), weighted @ y
            )
            result[i] += z[i] @ coefficient
        return result

    def observe(self, edits, forecast, preview, actual, *, parents=None, groups=None):
        z, keys, p, schema = self._inputs(edits, forecast, preview, parents, groups)
        observed = np.asarray(actual, float)
        if observed.shape != p.shape or not np.isfinite(observed).all():
            raise ValueError("Invalid measured differences")
        self.dimension = np.shape(edits)[1]
        self.schema = schema
        self.generation += 1
        residual = (observed - p) @ self.weights
        self.past.append((z, keys, residual, np.full(len(z), self.generation)))
        self.past = self.past[-self.window :]
