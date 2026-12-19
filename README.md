# Off-policy evaluation of contextual decisions from logged actions

A new policy frequently picks an action the logger rarely tried. Even when every action has support, the estimate can depend on a handful of observations. This implementation reports that dependence alongside the estimated value.

[Replicate the comparison](RESEARCH.md) · [Run locally](#run-the-study) · [Methods](docs/methods.md) · [Verification](docs/verification.md) · [Service guide](docs/operations.md)

## How far can the target policy move before overlap becomes costly?

Interpolating between the logger and the target raises estimated reward from **0.500 to 0.563** in this example. The weight-based effective sample size falls from 16 to 12.45 at the same time. [See the sensitivity analysis →](RESEARCH.md)

## What happens when early actions remove later choices?

The [sequential experiment](sequential/results.json) compares policy estimates with an exact finite-horizon return. As the simulated logging policy shifted, median effective sample size fell from 300 to 8.4. Coverage of the nominal 95% doubly robust interval fell from 96% to 82%.

[Cross-fitted policy evaluation over complete episodes](sequential/README.md) · [Study implementation](sequential/)

```mermaid
flowchart LR
    A["Context and propensities"]
    B["Session folds"]
    C["Action reward models"]
    D["Weighted corrections"]
    E["Cluster bootstrap"]
    A --> B --> C --> D --> E
```

## Run the study

Use Python 3.11 or 3.12 from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,service]'
policy-replay examples/input.json
python -m policyreplay.experiment
python -m pytest -q
```

The first command after installation reads [this input](examples/input.json) and writes a JSON report to standard output. The second runs the [controlled study](policyreplay/experiment.py). Compare your output with the [reference report](examples/report.json) and [recorded experiment](examples/experiment.json). Minor floating-point differences can occur across numerical libraries.

## What to look for

Compares four estimators against a known target policy value of 0.74 at three levels of action overlap.

Check the worst ratio across all actions before examining realized effective size. A dangerous action may never appear in the sampled decisions. The prediction model sees no training examples from the held-out session. Cluster resampling retains all rows from each selected session.

## [How much policy value is hidden by clipping?](docs/advanced-engine.md)

The [Go sensitivity analysis](engines/main.go) uses the complete action distributions to separate unsupported target mass from the mass removed by clipping. It also recomputes the estimate after deleting each session and reports the most influential deletion.

```sh
go run ./engines < examples/input.json
```

[Go implementation](engines/main.go) · [Test cases](engines/main_test.go) · [Example result](engines/result.json)

## Read the implementation

| Question | Start here |
| --- | --- |
| Which assumptions drive the result? | [Derivation, worked example and failure modes](docs/methods.md) |
| What does the estimator actually compute? | [Core implementation](policyreplay/model.py) and [audit](policyreplay/audit.py) |
| Which checks are independent? | [Verification protocol](docs/verification.md) and [Rust computation](native/check.rs) |
| How are runs stored and compared? | [Architecture and transaction model](docs/architecture.md) |
| How do I replay a batch? | [Operator guide](docs/operations.md) |
| How do I challenge the assumptions? | [Tests](tests) and [experiment design](docs/experiment.md) |

## Scope and provenance

Assumes known logging probabilities and independent sessions. This estimator does not model sequential effects. A clustered bootstrap of fixed out-of-fold scores omits variability from refitting the nuisance models. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

This research prototype includes AI-assisted code and documentation. The model, audit, experiment and Rust calculation are specific to this project. The local run service, Go client and Java comparison utility follow a shared implementation across the portfolio so each repository can run independently.
