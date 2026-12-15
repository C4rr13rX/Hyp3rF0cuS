"""Causal routing for any pair of competing forecasts, with optional local brain votes."""

import numpy as np
from .wizard import query


def pools(count):
    if not 1 <= count <= 56:
        raise ValueError("Use 1–56 metric pools")
    return [
        "lane",
        "forecastStrength",
        "previewStrength",
        *[f"metric{i}" for i in range(count)],
        "agreement",
        "last",
        "twoBack",
        "threeBack",
        "priorReliability",
        "choice",
    ]


def sign(x):
    return "p" if x > 0 else "n" if x < 0 else "z"


class Router:
    """Submit all contexts for one generation, then supply the observed differences."""

    def __init__(self, weights, brain=None):
        self.weights = np.asarray(weights, float)
        if (
            self.weights.ndim != 1
            or not np.isfinite(self.weights).all()
            or not (self.weights > 0).all()
        ):
            raise ValueError("Expected positive finite weights")
        self.pools = pools(len(self.weights))
        self.brain = brain
        self.memory = {}
        self.pending = {}
        self.generation = 0

    def _vector(self, x):
        x = np.asarray(x, float)
        if x.shape != self.weights.shape or not np.isfinite(x).all():
            raise ValueError("Invalid differences")
        return x

    def predict(self, context, forecast, preview):
        """Inputs are right loss minus left loss. Positive favors the left candidate."""
        if context in self.pending:
            raise ValueError("Context already pending")
        memory = self.memory.get(context, [])
        f = float(self._vector(forecast) @ self.weights)
        d = self._vector(preview)
        p = float(d @ self.weights)
        strength = lambda x: "s" if abs(x) < 0.001 else "m" if abs(x) < 0.01 else "l"
        direction = 1 if p >= 0 else -1
        key = [
            str(context),
            strength(f),
            strength(p),
            *[sign(x * direction) for x in d],
            sign(f * direction),
            *(["?"] * 3 + memory)[-3:][::-1],
            sign(sum(1 if x == "Y" else -1 for x in memory[-8:])),
        ]
        pred = lambda x: "Y" if x >= 0 else "N"
        votes = dict(forecast=pred(f), preview=pred(p), blend=pred(f + p))
        if self.brain is not None:
            n = len(self.pools)
            for name, values in [
                ("core", key[:-4]),
                ("time", key),
                ("recent", key[:3] + [None] * (len(key) - 7) + key[-4:]),
            ]:
                answer = query(self.brain, values, action_pool=n)
                votes[name] = (
                    votes["preview"]
                    if answer == "Y"
                    else votes["forecast"] if answer == "N" else votes["blend"]
                )
            votes["panel"] = pred(
                sum(1 if votes[k] == "Y" else -1 for k in ("core", "time", "recent"))
            )
            votes["guarded"] = (
                votes["panel"]
                if abs(f + p) <= 0.25 * (abs(f) + abs(p))
                else votes["blend"]
            )
        self.pending[context] = (key, votes, f, p)
        return votes.copy()

    def observe(self, actual):
        if not self.pending or actual.keys() != self.pending.keys():
            raise ValueError("Provide all pending contexts")
        outcomes = {k: float(self._vector(v) @ self.weights) for k, v in actual.items()}
        records = []
        for context, (key, votes, f, p) in self.pending.items():
            delta = outcomes[context]
            if abs(delta) < 1e-12:
                continue
            truth = "Y" if delta > 0 else "N"
            label = "Y" if truth == votes["preview"] else "N"
            if self.brain is not None:
                query(self.brain, key, label, action_pool=len(self.pools))
            self.memory[context] = (self.memory.get(context, []) + [label])[-8:]
            records.append(
                dict(
                    generation=self.generation + 1,
                    lane=context,
                    truth=truth,
                    diff=delta,
                    votes=votes,
                    forecast=f,
                    preview=p,
                )
            )
        self.pending.clear()
        self.generation += 1
        return records
