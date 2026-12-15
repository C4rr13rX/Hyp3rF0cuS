"""Two deterministic examples, with an optional local W1z4rDV1510n brain."""

import argparse, json, tempfile, time
from pathlib import Path
from threadpoolctl import threadpool_limits
from .search import Metric, Objective, optimize, POOLS
from .wizard import session


def problem(name):
    if name == "valley":
        bounds = {"x": (-2, 2), "y": (-1, 3)}

        def evaluate(p):
            return {"loss": (1 - p["x"]) ** 2 + 100 * (p["y"] - p["x"] ** 2) ** 2}

        def preview(p):
            return {"loss": (1 - p["x"]) ** 2 + 20 * (p["y"] - p["x"] ** 2) ** 2}

        return bounds, Objective({"loss": Metric(100)}), evaluate, preview
    bounds = {k: (1, 12) for k in ("width", "depth", "height")}

    def box(p):
        a, b, c = p.values()
        return dict(volume=a * b * c, area=2 * (a * b + b * c + a * c))

    def rounded(p):
        return box({k: round(v, 1) for k, v in p.items()})

    return (
        bounds,
        Objective(
            dict(
                volume=Metric(125, 1, True, unit="cm^3"),
                area=Metric(150, 0.01, limit=150, unit="cm^2"),
            )
        ),
        box,
        rounded,
    )


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=["valley", "box"], default="valley")
    parser.add_argument("--seed", type=int, default=682)
    parser.add_argument(
        "--node", type=Path, help="Local trusted executable supporting brain-api"
    )
    args = parser.parse_args()
    bounds, objective, evaluate, preview = problem(args.problem)

    def trial(strategy, call=None):
        result = optimize(
            bounds,
            objective,
            evaluate,
            preview=preview,
            strategy=strategy,
            seed=args.seed,
            context=args.problem,
            brain=call,
        )
        return dict(
            result["best"],
            feasible=result["feasible"],
            evaluations=result["history"][-1]["calls"],
            previews=result["history"][-1]["previews"],
        )

    results = {k: trial(k) for k in ("random", "regression", "preview", "adaptive")}
    if args.node:
        with tempfile.TemporaryDirectory(prefix="hyp3rf0cus-") as tmp:
            results["brain"] = session(
                Path(tmp),
                lambda call: trial("adaptive", call),
                time.monotonic() + 90,
                POOLS,
                args.node,
            )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
