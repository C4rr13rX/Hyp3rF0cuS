# Calibrated hybrid search

Use this Python 3.10+ module to prioritize experiments when independent edits can be measured on the same cases. Examples include audio pipelines, compiler tuning and layout optimization. The algorithm needs a reproducible benchmark and meaningful loss scales. It cannot certify a subjective quality or replace release tests.

## Run a two-metric example

Install the package first. Here each row is one test case and each column is a nonnegative loss. Lower is better. Convert a quantity to maximize into a loss first.

```python
from hyp3rf0cus import HybridSearch, propose

model = HybridSearch(scales=[10, 1], weights=[1, 2])
plan = propose([[100, 5]], [[80, 5]], [[100, 4]],
               [{"buffer": 64}, {"passes": 2}])
prediction = model.calibrate("hardware A", plan, [])
assert prediction["forecast"] == [[80, 4]]
assert prediction["margin"] > 0
history = [dict(group="hardware A", plan={**plan, **prediction},
                actual=[[130, 6]], clean=True)]
revised = model.calibrate("hardware A", plan, history)
assert revised["margin"] < prediction["margin"]
```

## Search protocol

1. Fix representative training cases and separate unseen evaluation cases. Version the inputs, metric definitions, units and control implementation. Start a new history if these change. Each group must use a fixed case order and the same metric order. Pool groups only within one comparable task.
2. Measure a common baseline O and two edits A and B. Reject overlapping edits, invalid configurations and equivalent outputs. Compare complementary changes that lead on different metrics. Supply optional interaction samples as matrices A + B − O − AB from previously measured identical transitions in other contexts. Deduplicate shared observations.
3. The predicted loss is A + B − O minus the sum of these interaction samples divided by their count plus two. Utility caps gains and losses at four material units per metric, then averages the worst case with the case mean. Margin compares the hybrid with the strongest of O, A and B.
4. Pass only completed earlier records to calibrate. Repeated failures reduce confidence. A related group contributes at most one equivalent observation. Only matching groups contribute raw metric corrections. Forecasts are corrected using actual minus predicted losses. The more conservative of metric correction and margin discount determines priority. The margin is a ranking heuristic, not a probability.
5. Prefer positive margins that meet all independent constraints. Freeze the plan before dispatch. Record the group, plan with forecast, actual measurements, validity flag, case IDs, version, inputs and start/end rounds. Invalid or incomplete measurements can carry clean=False and actual=None. Never introduce validation results into training. Group samples from one hybrid as a single record.
6. Compare alternatives chronologically using only trials completed before each dispatch. Repeat with the whole target group excluded. Count both wasted trials and missed winners. Retain a separate prospective evaluation. Stop expanding a stale family when no supported combinations remain and change the controls or benchmark. Check real outputs independently.
