# Policy Replay

Evaluate contextual bandit policies from logged propensities with cross-fitted reward models.

## Research question

How would a different action distribution change expected reward? Use per-action ridge regressions trained outside each session fold. The doubly robust estimate adds an importance-weighted reward residual to the model’s expectation under the target distribution. Compare with direct, inverse propensity and self-normalized estimates on the same interactions.

## Run an experiment

Use Python 3.11 or 3.12. The example runs locally without API keys or a network connection after installation.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
policy-replay examples/input.json
python -m pytest -q
```

[Input fixture](examples/input.json) · [Example output](examples/report.json) · [Implementation](policyreplay/model.py)

## Data and interpretation

One row represents one contextual bandit decision. Provide both complete action distributions in the same order, a zero-based sampled action, a scalar reward, numeric context and a session cluster. Folds partition clusters in first-appearance order. Every training fold must contain every action. Overlap is checked per context.

## Scope

Assumes known logging probabilities and independent sessions. This estimator does not model sequential effects. A clustered bootstrap of fixed out-of-fold scores omits variability from refitting the nuisance models. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

## Validation study

Report overlap diagnostics and clustered uncertainty for policy differences. Calculate the effective sample size of importance weights and the largest target-to-logging ratio over all supported actions. Resample whole clusters with replacement. Each bootstrap replicate divides the total paired score difference by its resampled interaction count.

See the [analysis](policyreplay/audit.py) and [regression cases](tests/test_audit.py). The command includes these results under `audit`.

## Reproduce the experiment

**Measure estimator error as action overlap deteriorates**

Simulate two equally frequent contexts and two actions with a known reward surface. The target policy selects the better action with probability 0.9 in each context. Decrease the logger’s probability of choosing that action. Compare estimation bias and root mean squared error over 100 independent logs at each setting.

```sh
python -m policyreplay.experiment
```

[Experiment code](policyreplay/experiment.py) · [Recorded results](examples/experiment.json) · [Checks](tests/test_experiment.py)
