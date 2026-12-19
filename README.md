# Off-policy evaluation of contextual decisions from logged actions

[![Tracked source bytes by language, including tests](docs/source-bytes.svg)](#implementation-map)

A new policy frequently picks an action the logger rarely tried. Even when every action has support, the estimate can depend on a handful of observations. This implementation reports that dependence alongside the estimated value.

Evaluate contextual bandit policies from logged propensities with cross-fitted reward models. The package runs as a Python command or as a local experiment service. The included study uses synthetic examples.

```mermaid
flowchart LR
    A["Context and propensities"]
    B["Session folds"]
    C["Action reward models"]
    D["Weighted corrections"]
    E["Cluster bootstrap"]
    A --> B --> C --> D --> E
```

## Additional analysis

**[How much policy value is hidden by clipping?](docs/advanced-engine.md)**

The [Go sensitivity analysis](engines/main.go) uses the complete action distributions to separate unsupported target mass from the mass removed by clipping. It also recomputes the estimate after deleting each session and reports the most influential deletion.

```sh
go run ./engines < examples/input.json
```

[Go implementation](engines/main.go) · [Test cases](engines/main_test.go) · [Example result](engines/result.json)

## Implementation map

The chart counts bytes in tracked source and test files by extension. It excludes data, documentation, lockfiles and workflow configuration. Rebuild it from the repository root with `python scripts/source_bytes.py` after staging new files. GitHub Linguist uses its own classification rules.

| Language | Module | Responsibility |
| --- | --- | --- |
| Python | [Model](policyreplay/model.py) · [FastAPI](policyreplay/service.py) | Research computation and experiment API |
| Go | [Batch client](cmd/batch/batch.go) | Concurrent submissions with ordered receipts |
| Rust | [Independent calculation](native/check.rs) | Recompute selected measurements from tabular observations |
| Java | [Comparison utility](native/Compare.java) | Validate keys and numerical tolerances |
| SQL | [SQLite schema](policyreplay/schema.sql) | Transactional storage and windowed comparisons |
| Shell | [Verification script](scripts/check.sh) | Build and run the cross-language checks |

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
