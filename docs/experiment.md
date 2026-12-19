# Experimental protocol

**Measure estimator error as action overlap deteriorates**

Simulate two equally frequent contexts and two actions with a known reward surface. The target policy selects the better action with probability 0.9 in each context. Decrease the logger’s probability of choosing that action. Compare estimation bias and root mean squared error over 100 independent logs at each setting.

## Reproduction

```sh
python -m policyreplay.experiment > reproduced.json
python -m pytest -q tests/test_experiment.py tests/test_audit.py
```

Run these commands from the repository root. The study constructs its own cases in [experiment.py](../policyreplay/experiment.py). Editing the CLI example changes a separate run. Keep both inputs when reporting a discrepancy.

## Recorded observation

Compares four estimators against a known target policy value of 0.74 at three levels of action overlap.

[Inspect the recorded values](../examples/experiment.json). The numbers describe one scripted experiment. Signal strength, sampling scheme and input distribution constrain any extrapolation.

## A falsification exercise

Set the target equal to the logger for every row. Each realized weight becomes one. The inverse propensity estimate must equal the observed mean. The doubly robust result can still differ in a finite sample.

Keep the original file unchanged and write the altered data to `alternative.json`. Run the following comparison before inspecting any aggregate metric.

```sh
policy-replay examples/input.json > baseline.json
policy-replay alternative.json > alternative-report.json
diff -u baseline.json alternative-report.json
```

A nonzero diff exit status is expected when the output changes. Check which fields moved, whether the change propagated to the audit and whether it is consistent with the mechanism above.

## What to record in a replication

Include the exact Git revision, input, Python version, dependencies, random seed where applicable and both reports. Describe any excluded cases, changed denominators or unavailable metrics. Record a null result as carefully as a positive one.

Check the worst ratio across all actions before examining realized effective size. A dangerous action may never appear in the sampled decisions. The prediction model sees no training examples from the held-out session. Cluster resampling retains all rows from each selected session.
