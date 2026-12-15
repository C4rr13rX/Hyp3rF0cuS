"""Evidence-gated routing for methods with different strengths across tasks."""

from collections import defaultdict
from math import isfinite
from statistics import mean, median


def key(scope):
    if not scope or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in scope.items()
    ):
        raise ValueError("Provide a nonempty mapping of names to categorical strings")
    return tuple(sorted(scope.items()))


def summary(gains):
    return dict(
        count=len(gains),
        wins=sum(g > 0 for g in gains),
        mean=mean(gains),
        median=median(gains),
    )


class ScopePolicy:
    """Select one challenger per observed context and independently confirm it."""

    def __init__(self, *, minimum=8, win_rate=0.7, margin=0.0, window=8):
        if (
            minimum < 2
            or not 0.5 < win_rate <= 1
            or not isfinite(margin)
            or margin < 0
            or window < 2
        ):
            raise ValueError("Invalid policy thresholds")
        self.minimum, self.win_rate, self.margin, self.window = (
            minimum,
            win_rate,
            margin,
            window,
        )
        self.rules = {}
        self.audit = {}
        self.recent = {}
        self.disabled = set()
        self.seen = set()

    def _pass(self, s):
        return (
            s["count"] >= self.minimum
            and s["wins"] / s["count"] >= self.win_rate
            and min(s["mean"], s["median"]) > self.margin
        )

    def fit(self, development, confirmation):
        if self.seen:
            raise ValueError("Use a new policy for a new study")
        seen = set()

        def group(records):
            groups = defaultdict(list)
            for r in records:
                k = key(r["scope"])
                identity = (k, r["trial"])
                if identity in seen:
                    raise ValueError("Repeated trial in the same scope")
                seen.add(identity)
                losses = r["losses"]
                if "baseline" not in losses or not all(
                    isfinite(v) for v in losses.values()
                ):
                    raise ValueError("Expected finite paired losses")
                groups[k].append(losses)
            return groups

        dev = group(development)
        validation = group(confirmation)
        for k, rows in dev.items():

            def evaluate(name, items):
                return (
                    summary([r["baseline"] - r[name] for r in items])
                    if items and all(name in r for r in items)
                    else None
                )

            scores = {
                name: evaluate(name, rows)
                for name in sorted(set().union(*rows) - {"baseline"})
            }
            eligible = [name for name, s in scores.items() if s and self._pass(s)]
            winner = max(eligible, key=lambda name: scores[name]["mean"], default=None)
            check = evaluate(winner, validation[k]) if winner else None
            self.audit[k] = dict(
                development=scores, challenger=winner, confirmation=check
            )
            if check and self._pass(check):
                self.rules[k] = winner
        self.seen = seen
        return self

    def choose(self, scope):
        k = key(scope)
        return "baseline" if k in self.disabled else self.rules.get(k, "baseline")

    def observe(self, scope, trial, baseline, candidate, *, valid=True):
        """Record a matched shadow trial and suspend a failed or deteriorating rule."""
        k = key(scope)
        if self.choose(scope) == "baseline":
            raise ValueError("No active rule")
        if (k, trial) in self.seen:
            raise ValueError("Repeated trial")
        self.seen.add((k, trial))
        if not valid or not all(map(isfinite, (baseline, candidate))):
            self.disabled.add(k)
        else:
            recent = (self.recent.get(k, []) + [baseline - candidate])[-self.window :]
            self.recent[k] = recent
            if len(recent) == self.window and (
                mean(recent) <= self.margin or median(recent) <= self.margin
            ):
                self.disabled.add(k)
        return self.choose(scope)
