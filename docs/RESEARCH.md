# Research notes and attribution

The code in this update was written independently from mathematical descriptions. The references below credit ideas and related work. No source code, diagrams, datasets, weights or paper text from these publications are bundled. The experiments use locally generated numerical inputs. The optional W1z4rDV1510n executable remains a separate installation.

## Choosing a method for a context

Lin Xu, Frank Hutter, Holger H. Hoos and Kevin Leyton-Brown, [SATzilla: Portfolio-based Algorithm Selection for SAT](https://doi.org/10.1613/jair.2490), 2008, study the use of instance features to select among solvers. Ke Li, Álvaro Fialho, Sam Kwong and Qingfu Zhang, [Adaptive Operator Selection With Bandits for a Multiobjective Evolutionary Algorithm Based on Decomposition](https://doi.org/10.1109/TEVC.2013.2239648), 2014, study operator credit and selection during search.

Hyp3rF0cu$ uses paired loss differences within an exact categorical scope. Development selects a candidate. A separate confirmation set can veto it. A rolling window of new matched outcomes can suspend it. We do not implement SATzilla or FRRMAB. This is a conservative alternative when the user can supply controlled paired trials.

## Proposal operators

Kenneth V. Price, Rainer M. Storn and Jouni A. Lampinen, [Differential Evolution](https://doi.org/10.1007/3-540-31306-0), 2005, describe search using differences between population members. Jingqiao Zhang and Arthur C. Sanderson, [JADE](https://doi.org/10.1109/TEVC.2009.2014613), 2009, investigate guidance by a subset of strong candidates. Our differential option replaces half the proposed points with a perturbed elite anchor plus a random multiple of an elite difference. We keep the usual selection budget and use a separate random stream.

M. J. D. Powell, [The BOBYQA algorithm for bound constrained optimization without derivatives](https://optimization-online.org/wp-content/uploads/2010/05/2616.pdf), 2009, motivated local quadratic modeling with a bounded step. Here we fit a least-squares model of signed differences, check a later slice of the available history, require strictly positive curvature and limit the step. This is a narrow proposal rule, independent of the BOBYQA implementation.

## Population evaluation

Julian Blank and Kalyanmoy Deb, [pymoo](https://doi.org/10.1109/ACCESS.2020.2990567), 2020, and the [population evaluation guide](https://www.pymoo.org/interface/problem.html) motivated an ordered batch evaluator. The callbacks here receive ordinary Python dictionaries and can use a backend of the caller's choice.

## Reproduction

Run `python -m benchmarks.paired` from the checkout. Each of five tasks has 10 development seeds, 12 confirmation seeds and 20 final seeds. Every strategy uses 384 full evaluations per run. The box and valley also use 1,472 preview evaluations per run. Lower loss wins. Box loss is 125 minus measured feasible volume. The other tasks use their objective directly.

| Problem | Selection | Test wins vs baseline | Baseline loss sum | Selected loss sum |
|---|---|---:|---:|---:|
| Valley | Differential | 19/20 | 0.044354 | 0.002360 |
| Box | Baseline | 0/20 | 9.028640 | 9.028640 |
| Bowl | Quadratic | 20/20 | 0.758214 | < 1e-20 |
| Coupled | Quadratic | 20/20 | 4.300335 | < 1e-20 |
| Waves | Baseline | 0/20 | 14.017197 | 14.017197 |

The box and wave rows are ties by construction. Results are from one local CPU and can vary with floating-point libraries. The two quadratic examples have exactly the structure assumed by the fitted model. Test seeds change the search trajectory within these five functions. They do not establish transfer to unseen function families. These thresholds are engineering screens, not confidence guarantees. Collect new data before making another selection against these benchmarks.
