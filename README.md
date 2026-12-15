# Hyp3rF0cu$

[![Checks](https://github.com/C4rr13rX/Hyp3rF0cuS/actions/workflows/checks.yml/badge.svg)](https://github.com/C4rr13rX/Hyp3rF0cuS/actions/workflows/checks.yml)

**A CPU toolkit for deciding which experiment to run next.** Supply candidates and measurements. Hyp3rF0cu$ keeps track of how each change helped or hurt each objective, tests combinations and learns when a cheaper approximation deserves a vote.

Consider a packing problem. Increasing the height of a box may raise its volume and its material cost. A single pass/fail label loses both magnitudes. Here you can retain the change in cubic centimeters, the change in square centimeters and a firm cap on available material. The same API can select compiler settings, compare scheduling policies or tune a numerical solver.

## Choose an entry point

| What you have | Entry point | What you get |
|---|---|---|
| A table of measured candidates with arbitrary IDs | [Objective.best](hyp3rf0cus/search.py) | Best feasible ID, or the least violating ID if all fail |
| A function of bounded numerical parameters | [optimize](hyp3rf0cus/search.py) | Best observed parameters, measurements, feasibility and per-generation signed changes |
| Two edits measured against the same baseline | [propose and HybridSearch](docs/HYBRID-SEARCH.md) | Predicted joint effect and a calibrated priority margin |
| An existing optimizer with two competing forecasts | [Router](hyp3rf0cus/routing.py) | Paired recommendations by context, followed by feedback when results arrive |
| Histories of specialist votes | [wiring](hyp3rf0cus/wiring.py) | Sparse gates using agreement and delayed correctness signals |

## Run it locally

Python 3.11 or newer, NumPy and threadpoolctl are sufficient for the default examples. No external service or training dataset is required.

```sh
git clone https://github.com/C4rr13rX/Hyp3rF0cuS.git
cd Hyp3rF0cuS
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run

```sh
python -m pip install .
python -m unittest discover -s tests -v
python -m hyp3rf0cus --problem valley --seed 682
python -m hyp3rf0cus --problem box --seed 682
```

The valley example searches a curved two-variable objective with a known minimum of zero at (1, 1). The box example maximizes volume under a 150 cm² surface-area limit with a small secondary preference for less material. The largest possible volume under that cap is 125 cm³. Both demos print JSON with the measured result of each strategy. Compare feasibility first, then measurements.

## Define a problem

```python
from hyp3rf0cus import Metric, Objective, optimize

objective = Objective({
    "latency": Metric(scale=10, weight=2, unit="ms"),
    "throughput": Metric(scale=100, maximize=True, unit="items/s"),
    "memory": Metric(scale=128, limit=256, unit="MiB"),
})

# A synthetic simulator. Replace its body with your own measurement.
def measure(x):
    cache, workers = x["cache"], round(x["workers"])
    return {
        "latency": 4 + 120 / cache + 0.4 * workers,
        "throughput": 30 * workers * cache / (cache + 16),
        "memory": cache + 20 * workers,
    }

result = optimize(
    {"cache": (4, 256), "workers": (1, 12)},
    objective, measure, seed=42, generations=20, population=16,
)
if result["feasible"]:
    print(result["best"]["parameters"], result["best"]["metrics"])
else:
    print("No feasible configuration found")
```

A metric scale is a meaningful unit of change. A 10 ms improvement with scale 10 contributes one scaled unit before weighting. Maximization reverses the sign. A limit is an upper bound for a minimized metric and a lower bound for a maximized metric. The rank tuple contains summed scaled constraint violation followed by weighted loss. Lower ranks win. The unit string documents the measurement and performs no conversion.

The search generates continuous values. Round integers or decode enumerated options inside your evaluator and apply the same decoding to the returned parameters. Decoding can create duplicate configurations. Cache costly deterministic measurements in your adapter when appropriate. For unordered IDs, pass a mapping directly to `objective.best`. Check `objective.rank(measurements[winner])[0] == 0` before using the winner.

## How the search learns

1. Evaluate a seeded initial population. Keep the best third as parents.
2. Cross parents and perturb their normalized coordinates. Keep an exploration budget. After four stagnant generations the search reserves half the next batch for random points.
3. Retain signed metric and parameter changes for each child relative to a measured parent, including unsuccessful children. Fit a regularized response model on up to eight recent generations. Problems with up to 24 parameters include quadratic and interaction terms. Wider problems use main effects.
4. A cheap optional `preview(parameters)` returns the same metric names and units. When the preview and regression disagree, adaptive search measures both preferred proposals before assigning credit. Recent comparisons guide the allocation of the remaining proposals.
5. Always select the final incumbent from full measurements. An infeasible incumbent is explicitly marked.

The four strategies are `random`, `regression`, `preview` and `adaptive`. A run spends exactly `generations * population` full evaluations. When enabled, preview search adds `4 * population * (generations - 1)` preview calls. Equal full budgets can have very different wall times. Check both counters before attributing a gain to an algorithm.

## Feed an existing system

You can keep your existing search and use only the comparison layer. Each vector is **right candidate loss minus left candidate loss** in a fixed order. Scale each dimension consistently and reverse maximized measurements first. A positive weighted difference favors the left candidate.

```python
from hyp3rf0cus import Router

router = Router([0.7, 0.3])
votes = router.predict("workload-A", forecast=[0.2, -0.1], preview=[-0.3, 0.1])
print(votes)  # Y favors left, N favors right
records = router.observe({"workload-A": [-0.1, 0.05]})
print(records[0]["truth"])
```

Call predict once per context in a generation. Observe requires the entire pending batch. Outcomes near zero are treated as ties and skipped. The router retains recent outcomes separately per context. Each record includes the signed observed difference and votes. Sum the absolute differences for wrong choices to measure regret. A strategy that wins more often can still make more expensive mistakes.

## Optional W1z4rDV1510n integration

Supply a trusted local [W1z4rDV1510n](https://github.com/C4rr13rX/W1z4rDV1510n) executable supporting `brain-api`, multi-pool prediction and consolidation. The executable is distributed separately.

```sh
python -m hyp3rf0cus --problem box --node /path/to/w1z4rd_node
```

The CLI starts a temporary brain on loopback, gives it separate identity and deployment files, and stops the process when the session ends. Use a private, dedicated directory with [wizard.session](hyp3rf0cus/wizard.py) for custom runs. The binary executes with your account permissions. Only run one you trust. Context IDs are sent to the local node, so use opaque IDs. The node must support the required endpoints. A missing vote falls back to a conventional rule. Transport errors stop the experiment.

The optimizer uses pools for progress, proposal agreement, distance and previous outcomes. The independent Router uses one pool per metric plus strength, agreement, lag and reliability pools. Create its session with `hyp3rf0cus.routing.pools(len(weights))` and pass the callback to `Router(weights, brain=call)`. Separate brain state whenever the meaning of an input, scale, target or label changes.

The optional wiring experiment consumes six named specialist vote streams. It evolves the influence of current agreement and correctness at delays of one, two and three generations. It changes the readout weights in Python. The underlying node implementation stays untouched. See [the wiring tests](tests/test_evolve_wiring.py) for the expected record layout.

## Validation and boundaries

- Keep tuning, preview and final evaluation data separate. Preserve earlier histories for replay. A sample used to choose a strategy is development data from that point on.
- Measure baseline, inexpensive preview, blend and learned variants separately. Compare matched seeds and full evaluation budgets, then check on fresh cases.
- Count errors and their magnitude. Check failed constraints, variability, inference cost and wall time. Keep a simple fallback when a learned specialist fails to transfer.
- Bounds and limits rank measurements. They cannot protect a physical device from unsafe proposals. Enforce safety and authorization inside the evaluator before causing side effects.
- The examples exercise numerical search. Results depend on the objective and evaluation budget. No general performance guarantee is implied.

## Development

Use `python -m pip install -e .` for an editable checkout. Run the tests and both examples before submitting changes. CI runs the default, node-free checks on Python 3.11 and 3.13. Keep private adapters, traces, datasets, credentials, checkpoints and executables outside the package.
