"""Portable, deterministic hybrid experiment scoring. Python 3.10+, stdlib only."""

from collections import Counter
from math import isfinite
from statistics import mean


def difference(a, b):
    return [
        [round(x - y, 7) for x, y in zip(u, v, strict=True)]
        for u, v in zip(a, b, strict=True)
    ]


def propose(baseline, left, right, parents, interactions=()):
    """Predict A+B-O minus shrunk historical interaction benefits."""
    if len(parents) != 2 or not all(parents) or set(parents[0]) & set(parents[1]):
        raise ValueError("expected two nonempty, disjoint edits")
    dx, dy = difference(baseline, left), difference(baseline, right)
    correction = [
        [
            sum(s[i][j] for s in interactions) / (2 + len(interactions))
            for j in range(len(row))
        ]
        for i, row in enumerate(baseline)
    ]
    predicted = difference(difference(left, dy), correction)
    return dict(
        baseline=baseline,
        parents=parents,
        benefits=[dx, dy],
        forecast=[[max(0, x) for x in row] for row in predicted],
        interaction=correction,
        support=len(interactions),
    )


class HybridSearch:
    """Use aligned, nonnegative loss matrices (cases x metrics). Lower is better."""

    def __init__(self, scales, weights):
        self.scales, self.weights = tuple(scales), tuple(weights)
        if (
            not self.weights
            or len(self.scales) != len(self.weights)
            or not all(isfinite(x) and x > 0 for x in self.weights + self.scales)
        ):
            raise ValueError("expected one positive scale and weight per metric")

    def utility(self, delta):
        scores = []
        for row in delta:
            if not all(map(isfinite, row)):
                raise ValueError("missing or nonfinite metric")
            scores.append(
                sum(
                    w * max(-4, min(4, x / s))
                    for w, x, s in zip(self.weights, row, self.scales, strict=True)
                )
            )
        return (min(scores) + mean(scores)) / 2

    def margin(self, plan, values):
        return self.utility(difference(plan["baseline"], values)) - max(
            0, *map(self.utility, plan["benefits"])
        )

    def calibrate(self, group, plan, records, mode="balanced"):
        """Records contain group, plan, actual and clean. Only pass earlier completed trials."""
        if mode not in ("raw", "local", "pooled", "direction", "balanced", "robust"):
            raise ValueError("unknown calibration mode")
        raw = plan.get("rawForecast", plan["forecast"])
        raw_margin = self.margin(plan, raw)
        correction = [[0.0] * len(self.scales) for _ in raw]
        mass = local = loss = absolute = 0.0
        keys = set().union(*plan["parents"])
        cap = 4 * max(self.weights)
        records = tuple(records)
        counts = Counter(t["group"] for t in records)
        for r in records:
            if mode == "raw":
                break
            prior = r["plan"]
            old = prior.get("rawForecast", prior["forecast"])
            previous = set().union(*prior["parents"])
            common = keys & previous
            overlap = len(common) / len(keys | previous)
            same = r["group"] == group
            weight = (0.3 + 0.7 * overlap) if same else 0.1 * overlap
            if mode in ("balanced", "robust") and not same:
                # At most one equivalent observation per outside group.
                weight = (0.5 + 0.5 * overlap) / counts[r["group"]]
            if mode == "direction":
                # Similar predicted strengths and costs, in material units.
                def profile(p):
                    return [
                        max(-1, min(1, mean(col) / s))
                        for col, s in zip(
                            zip(
                                *difference(
                                    p["baseline"], p.get("rawForecast", p["forecast"])
                                )
                            ),
                            self.scales,
                            strict=True,
                        )
                    ]

                distance = mean(
                    abs(x - y) for x, y in zip(profile(plan), profile(prior))
                )
                weight *= 1 / (1 + distance)
            if not weight:
                continue
            predicted = self.margin(prior, old)
            observed = (
                self.margin(prior, r["actual"]) if r["clean"] else -max(1, predicted)
            )
            miss = predicted - observed
            loss += weight * max(-1, min(2, miss / max(1, predicted)))
            if mode == "robust":
                miss = cap * miss / (cap + abs(miss))
            if same or mode != "local":
                absolute += weight * max(-cap, min(cap, miss))
            mass += weight
            if not (same and common and r["clean"] and len(old) == len(raw)):
                continue
            local += overlap
            for i, row in enumerate(difference(r["actual"], old)):
                for j, x in enumerate(row):
                    bound = 4 * self.scales[j]
                    correction[i][j] += overlap * max(-bound, min(bound, x))
        forecast = [
            [round(max(0, x + c / (2 + local)), 7) for x, c in zip(row, bias)]
            for row, bias in zip(raw, correction)
        ]
        corrected = self.margin(plan, forecast)
        # Avoid double counting a miss. Only the largest discount applies.
        conservative = min(
            corrected,
            raw_margin - max(0, max(1, raw_margin) * loss, absolute) / (2 + mass),
        )
        return dict(
            rawForecast=raw,
            forecast=forecast,
            rawMargin=raw_margin,
            margin=conservative,
            risk=raw_margin - conservative,
            calibrationWeight=round(mass, 4),
            localWeight=round(local, 4),
            method=mode,
        )
