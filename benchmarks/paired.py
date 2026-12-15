"""Paired development, confirmation and untouched test runs for scope selection."""

import json
from threadpoolctl import threadpool_limits
import numpy as np
from hyp3rf0cus import optimize, Metric, Objective
from hyp3rf0cus.__main__ import problem


def bench(name):
    if name in ("valley", "box"):
        return problem(name)
    bounds = {str(i): (-4, 4) for i in range(6)}

    def f(p):
        x = np.array(list(p.values())) - 0.317
        if name == "waves":
            return {"loss": sum(x * x + 1 - np.cos(x * 5))}
        if name == "coupled":
            return {"loss": sum(np.cumsum(x) ** 2)}
        return {"loss": x @ x}

    return bounds, Objective({"loss": Metric()}), f, None


OPTIONS = {
    "baseline": {},
    "quadratic": {"quadratic": True},
    "differential": {"differential": True},
}


@threadpool_limits.wrap(limits=1)
def evaluate(seeds):
    for name in ("valley", "box", "bowl", "coupled", "waves"):
        bounds, objective, evaluate_one, preview = bench(name)
        scope = dict(
            problem=name, dimensions=str(len(bounds)), preview=str(bool(preview))
        )
        for seed in seeds:
            losses = {}
            for method, options in OPTIONS.items():
                result = optimize(
                    bounds,
                    objective,
                    evaluate_one,
                    preview=preview,
                    seed=seed,
                    **options,
                )
                if not result["feasible"]:
                    raise ValueError("No feasible result")
                m = result["best"]["metrics"]
                losses[method] = 125 - m["volume"] if name == "box" else m["loss"]
            yield dict(scope=scope, trial=str(seed), losses=losses)


from hyp3rf0cus import ScopePolicy


def report(dev, confirm, test):
    policy = ScopePolicy().fit(dev, confirm)
    results = {}
    for row in test:
        scope = row["scope"]
        method = policy.choose(scope)
        sums = results.setdefault(
            scope["problem"],
            dict(method=method, baseline=0.0, selected=0.0, wins=0, runs=0),
        )
        a, b = row["losses"]["baseline"], row["losses"][method]
        sums["baseline"] += a
        sums["selected"] += b
        sums["wins"] += int(b < a)
        sums["runs"] += 1
    return results


if __name__ == "__main__":
    batches = [
        list(evaluate(seeds)) for seeds in (range(10), range(200, 212), range(500, 520))
    ]
    print(json.dumps(report(*batches), indent=2))
