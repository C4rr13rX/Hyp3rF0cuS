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

## Automatic selection by scope

Use [ScopePolicy](hyp3rf0cus/scopes.py) when an operator helps some tasks and hurts others. Each record supplies categorical features available before a run, a matched trial ID, and lower-is-better losses measured under the same budget. Choose features meaningful to your task. Include a version when changing the evaluator or budget.

```python
from hyp3rf0cus import ScopePolicy

def records(start):
    for trial in range(start, start + 10):
        for mode in ("smooth", "irregular"):
            yield dict(scope={"mode": mode}, trial=trial,
                       losses={"baseline": 2, "challenger": 1 if mode == "smooth" else 3})

policy = ScopePolicy().fit(records(0), records(10))
assert policy.choose({"mode": "smooth"}) == "challenger"
assert policy.choose({"mode": "irregular"}) == "baseline"
assert policy.choose({"mode": "new"}) == "baseline"
policy.observe({"mode": "smooth"}, trial=20, baseline=2, candidate=1)
```

Map the returned name to an approved option set before calling optimize. The [paired benchmark](benchmarks/paired.py) provides a complete example. Scope matching is exact. At least eight matched trials, a 70% win rate and positive mean and median improvements are required in both stages by default. A failed confirmation keeps the baseline. Use a separate final test to report the result. For ongoing use, pass matched checks to observe. An invalid result or a full eight-trial window with a nonpositive mean or median gain suspends that rule. Keep a versioned trial log outside the library and refit on new evidence. There is no background collection.

Two optional proposal controls default to off. Set `differential=True` to explore differences between elite candidates. Set `quadratic=True` for a tightly checked stationary-point proposal on problems with up to 24 parameters and no metric limits. These controls were evaluated separately. Combinations require their own evidence.

For expensive evaluators, pass `evaluate_batch` or `preview_batch` in addition to the corresponding single-candidate callable. Each batch callback receives a list of parameter dictionaries and returns exactly one measurement dictionary per candidate in input order. A batch replaces the corresponding scalar calls. The counters still count candidates. Verify equivalence before relying on a faster backend.

See [research credits, method details and measured outcomes](docs/RESEARCH.md).

## Correct a cheap preview with earlier measurements

Use one `ResidualMemory` per task with stable units. Each row describes a candidate change relative to its parent. Use scaled edits, signed metric changes and positive loss weights. Lower scores are better.

```python
from hyp3rf0cus import ResidualMemory

memory = ResidualMemory([1.0])
edits = [[1.0], [-1.0]]
forecast = [[0.2], [-0.2]]
preview = [[0.1], [-0.1]]
for batch in range(4):
    scores = memory.predict(edits, forecast, preview)
    # Replace these toy measurements with results for evaluated rows only.
    memory.observe(edits, forecast, preview, [[0.4], [-0.4]])
assert abs(scores[0] - 0.4) < 0.001
```

The first three batches use the preview alone. The next predictions use up to 32 completed batches. Three cosine similarities compare edit direction, preview and forecast. Relative age favors recent examples. A local ridge fit estimates the weighted preview error. The similarity weights are fixed by formula. Compare against `mode="recent"`, `"uniform"` and `"shuffled"` on the same proposals. Check final outcomes separately before letting predictions steer search. Keep validation measurements out of memory.

### Preserve context across trials

An identical move can have opposite effects at two starting points. Two previews with the same mean can also disagree across groups. Pass optional `parents` and `groups` to both methods to retain these differences.

```python
from hyp3rf0cus import ResidualMemory

model = ResidualMemory([1])
inputs = ([[1], [1]], [[0], [0]], [[0], [0]])
context = dict(parents=[[-1], [0]], groups=[[[1], [-1]], [[-1], [1]]])
for _ in range(3):
    model.observe(*inputs, [[-1], [1]], **context)
left, right = model.predict(*inputs, **context)
assert left < 0 < right
```

Use the same scales and group order throughout. Parents have the shape of the edits. Groups have axes for trial, group and metric. Their unweighted mean must equal the preview. Only include information available before the decision. The correction fits changes in pairwise products of coordinates and deviations from group means. Similarity still uses the original three inputs. For d coordinates, parent interactions add d(d+1)/2 columns to the local regression. Test each input separately and together on later data. Larger fits can become slower or less accurate with limited history.

## Credits and research lineage

Hyp3rF0cu$ is developed under **[C4rr13rX](https://github.com/C4rr13rX)**. The optional [W1z4rDV1510n](https://github.com/C4rr13rX/W1z4rDV1510n) brain and its multi-pool runtime are a separate C4rr13rX project. The public implementation here uses original code. The publications below informed the design, comparisons and experiments. Their authors do not endorse this project.

### Optimization and evaluation

- **Lin Xu, Frank Hutter, Holger H. Hoos and Kevin Leyton-Brown** — [SATzilla](https://doi.org/10.1613/jair.2490). Choosing a method based on the current problem.
- **Ke Li, Álvaro Fialho, Sam Kwong and Qingfu Zhang** — [Adaptive operator selection with bandits](https://doi.org/10.1109/TEVC.2013.2239648). Assigning credit to competing search operators.
- **Kenneth V. Price, Rainer M. Storn and Jouni A. Lampinen** — [Differential Evolution](https://doi.org/10.1007/3-540-31306-0). Proposing moves from population differences.
- **Jingqiao Zhang and Arthur C. Sanderson** — [JADE](https://doi.org/10.1109/TEVC.2009.2014613). Using strong candidates to guide population search.
- **M. J. D. Powell** — [BOBYQA](https://optimization-online.org/wp-content/uploads/2010/05/2616.pdf). Local quadratic approximations and bounded moves.
- **Julian Blank and Kalyanmoy Deb** — [pymoo](https://doi.org/10.1109/ACCESS.2020.2990567) and its [population evaluation documentation](https://www.pymoo.org/interface/problem.html). Batch evaluation of candidates.
- **H. H. Rosenbrock** — [The curved valley test function](https://doi.org/10.1093/comjnl/3.3.175) used in the demo.

### Prediction, memory and feedback research

- **Arthur E. Hoerl and Robert W. Kennard** - [Ridge regression](https://doi.org/10.1080/00401706.1970.10488634). Stabilizing the fit when predictors overlap.
- **William S. Cleveland and Susan J. Devlin** - [Locally weighted regression](https://doi.org/10.1080/01621459.1988.10478639). Fitting a separate correction near each query.
- **Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio** — [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473). Learning which earlier inputs matter to a prediction.
- **Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin** — [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Comparing evidence through multiple attention heads.
- **Zihang Dai, Zhilin Yang, Yiming Yang, Jaime Carbonell, Quoc V. Le and Ruslan Salakhutdinov** — [Transformer-XL](https://arxiv.org/abs/1901.02860). Carrying context forward and representing relative position.
- **Urvashi Khandelwal, Omer Levy, Dan Jurafsky, Luke Zettlemoyer and Mike Lewis** — [Generalization through Memorization](https://arxiv.org/abs/1911.00172). Retrieving similar historical cases alongside a model forecast.

<details>
<summary>Additional background reviewed during design</summary>

- **Mark Herbster and Manfred K. Warmuth** — [Tracking the Best Expert](https://doi.org/10.1023/A:1007424614876). Prediction under changing expert performance.
- **Pierre Gaillard, Gilles Stoltz and Tim van Erven** — [A second-order bound with excess losses](https://proceedings.mlr.press/v35/gaillard14.html). Comparing prediction strategies by their relative losses.
- **Ryoji Tanabe and Alex Fukunaga** — [Success-history based parameter adaptation for differential evolution](https://www.metahack.org/CEC2013-SHADE.pdf). Learning from past search outcomes.
- **Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever and Dario Amodei** — [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165). Prediction with contextual examples.
- **Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals and Laurent Sifre** — [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556). Balancing data and computation.

</details>

### Software

Thanks to the [Python](https://www.python.org/) community, [NumPy contributors](https://numpy.org/), [threadpoolctl maintainers](https://github.com/joblib/threadpoolctl), [setuptools maintainers](https://setuptools.pypa.io/), [Black contributors](https://github.com/psf/black) and the maintainers of [actions/checkout](https://github.com/actions/checkout) and [actions/setup-python](https://github.com/actions/setup-python). See [research notes](docs/RESEARCH.md) for implementation differences and scope limits.

External evaluation also used [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html). Credit to Fabian Pedregosa, Gaël Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier Grisel, Mathieu Blondel, Peter Prettenhofer, Ron Weiss, Vincent Dubourg, Jake Vanderplas, Alexandre Passos, David Cournapeau, Matthieu Brucher, Matthieu Perrot, Édouard Duchesnay and the [scikit-learn contributors](https://github.com/scikit-learn/scikit-learn/graphs/contributors). The package runs without scikit-learn.
