# Evaluating an agent policy from decisions somebody else logged

A candidate policy appears to raise mean reward from **0.5000 to 0.5625**. Three estimators agree to the last decimal. The log contains only eight sessions, though, and the interval for the change stretches from a loss of 0.1375 to a gain of 0.2125. Would you recommend the new policy on that evidence?

This repository is a working investigation of how much a log can support. It includes a contextual bandit evaluator, a tool for accounting for probability mass discarded by clipping, and a finite-horizon simulator where the value of the proposed policy can be calculated exactly.

[Reproduce the run](#run-the-study) · [Inspect the contract](#before-reading-a-reward) · [Follow one session](#a-session-under-the-microscope) · [Stress the estimates](#how-much-overlap-is-enough) · [Evaluate a sequence](#when-the-action-changes-the-next-state) · [Find a failure](#debugging-a-replay)

## Choose the calculation that matches the decision

```mermaid
flowchart TD
    A["What can this action change?"] --> B{"Future states or available actions?"}
    B -->|Yes| C["Model complete episodes"]
    B -->|No| D{"Positive logger mass on target actions?"}
    C --> E["Sequential value and interval study"]
    D -->|Yes| F["Cross fitted contextual evaluation"]
    D -->|No| G["Account for unsupported probability"]
    F --> H["Inspect session influence and clipping"]
    G --> I["Revise the estimand or collect more evidence"]
```

| Decision | Estimand | Start here |
|---|---|---|
| Change the action selected for each recorded context | Mean reward under the candidate distribution on these contexts | [Evaluator](policyreplay/model.py) and [audit](policyreplay/audit.py) |
| Limit the influence of a rare event | Retained reward contribution and bounds on what the cap discards | [Mass accounting](docs/advanced-engine.md) |
| Change when an agent retrieves evidence or submits an answer | Expected discounted return over entire episodes | [Sequential evaluation](sequential/README.md) |

A session identifier handles related observations in cross-fitting and resampling. It cannot turn a collection of decisions into a sequential causal model. If the proposed policy obtains different evidence, the next context will also change. Skipping that distinction can produce an accurate answer to the wrong question.

## Run the study

In a fresh checkout, use Python 3.11 or 3.12. All experiments below generate their own data or read the small committed fixtures.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,service]'
policy-replay examples/input.json > replay.json
python -m policyreplay.experiment > overlap.json
python -m sequential --episodes 300 --repeats 250 --seed 314159 > episodes.json
python -m pytest -q
```

Compare your files with the [contextual report](examples/report.json), [overlap experiment](examples/experiment.json) and [episode results](sequential/results.json). Start with the estimates and operational assumptions before looking for differences in floating-point output.

With Go 1.22 or later, run the clipping sweep on the same log.

```sh
go run ./engines -caps 0.5,1,2,5 -lower 0 -upper 1 < examples/input.json
go test ./engines
```

The [recorded sweep](engines/result.json) also includes the default cap of ten. Above 1.6 every observation in this fixture retains its original weight.

## Before reading a reward

Open the [decision log](examples/input.json). Each record joins information available at decision time to the outcome observed afterward. Recover the exact action order used by the original logger. Swapping two probability columns can leave every array normalized while reversing the interpretation of a weight.

| Field | Contract | Audit question |
|---|---|---|
| `cluster` | One identifier shared by related decisions | Could a second identifier refer to the same underlying session? |
| `context` | A finite vector of fixed width | Were these features available before the action? |
| `action` | Zero-based integer index | Does it point to the executed choice after any fallback? |
| `logging` | Distribution that generated the choice | Does it include masks, overrides and routing rules? |
| `target` | Candidate distribution over the same alternatives | Was it fixed before viewing evaluation outcomes? |
| `reward` | Finite realized outcome | Are outcome windows and measurement rules comparable? |

The evaluator checks both distributions on every row. If the candidate assigns positive probability to any action the logger could never choose, a contextual replay fails immediately. This protects against a particularly quiet failure. A ratio computed only on actions that occurred can look perfectly tame while ignoring the inaccessible action entirely.

A different failure can occur even with full distributional support. The finite sample might contain no observation from a particular action in a training fold. An action-specific regression then has nothing to fit. Inspect action counts by session before trying a different split.

## A session under the microscope

The first two decisions belong to `s0`. Both use a uniform logger. The target places probability 0.7 on action zero and 0.3 on action one. The first action received reward one, the second reward zero. Their target-to-logging ratios are 1.4 and 0.6.

The example uses four folds. Session codes follow first appearance and the code modulo four selects the fold. Sessions `s0` and `s4` therefore leave the training set together. For each action the [regression routine](policyreplay/model.py) centers its training contexts and rewards, solves a ridge system with penalty 0.5, then predicts both actions for the held-out decisions.

```mermaid
flowchart TB
    A["Eight sessions"] --> B["Hold out s0 and s4"]
    A --> C["Fit on the other six"]
    C --> D["Action zero model"]
    C --> E["Action one model"]
    D --> F["Two predictions per held out row"]
    E --> F
    B --> F
    F --> G["Average under the target"]
    F --> H["Correct on the logged action"]
    G --> I["One score per decision"]
    H --> I
```

For `s0` the fitted rewards are 1/3 and 2/3. Their target-weighted mean is 0.7 × 1/3 + 0.3 × 2/3 = 0.4333. Add the weighted prediction error for the action actually taken.

| Row | Direct prediction | Weighted residual | Doubly robust score |
|---|---:|---:|---:|
| Action zero | 0.4333 | 1.4 × (1 − 1/3) | 1.3667 |
| Action one | 0.4333 | 0.6 × (0 − 2/3) | 0.0333 |

The first score exceeds the largest possible reward. It is an estimating contribution, so replacing it by one would alter the estimator. For this session the two scores average to 0.7. Inverse propensity scoring gives the same answer because these two rows cover both actions exactly once at the same context. The cancellation is a useful fixture check.

### Four answers from the same rows

The full report contains sixteen decisions. **Direct** averages the model predictions under the target and gives 0.5052. **IPS** divides the sum of weighted rewards by sixteen. **Self-normalized IPS** divides by the realized weight sum instead. Here that sum also equals sixteen. **Doubly robust** averages the corrected scores in the table’s last column across all sessions. The latter three estimates coincide at 0.5625.

For a reproducible perturbation, follow [the policy interpolation experiment](RESEARCH.md). Moving halfway from the logger to the candidate raises the estimated value to 0.53125. The effective row count falls from 16 to 14.94. At the full target it falls further to 12.45. This diagnostic is the squared sum of the realized weights divided by the sum of squared weights. It describes weight concentration, while the independent sampling units remain the eight sessions.

### What the interval covers

Subtract each observed reward from its corrected score. Sum these paired differences within sessions. On each of 500 bootstrap draws the [audit](policyreplay/audit.py) samples eight sessions with replacement and divides the total paired difference by the number of resampled decisions. Longer sessions retain their larger contribution to this decision-weighted quantity.

The percentile interval for the change includes zero. It conditions on the fitted out-of-fold predictions. Refitting the reward models could introduce additional variation, and eight sessions provide little information about population tails. Record both qualifications next to the estimate.

### A control run with a known answer

Set each target vector to its corresponding logging vector while keeping actions, contexts and rewards fixed. Every sampled importance weight becomes one. The IPS and self-normalized estimates must then equal observed mean reward. The corrected score can still differ from the observed reward on a particular decision because the regression averages over actions. In the balanced fixture those residual differences cancel in the aggregate.

To check resampling separately, [the audit tests](tests/test_audit.py) construct four identical sessions. Each contains one observation of each action and both outcomes are deterministic. Changing target mass on the rewarding action from 0.5 to 0.8 raises the expected change from zero to 0.3. Every bootstrap draw repeats that same difference. A nonzero interval width on this test would be a reason to inspect session grouping before interpreting overlap.

## How much overlap is enough?

The [controlled study](policyreplay/experiment.py) gives the better action a success probability of 0.8 and the other action 0.2. The target chooses the better action with probability 0.9. Its exact value is therefore 0.9 × 0.8 + 0.1 × 0.2 = **0.74**.

Each cell shows root mean squared error over 100 independent synthetic logs with 200 decisions each. The two possible contexts alternate. Regressions use five folds and a penalty of 0.1.

| Logger probability of better action | Direct | IPS | Self-normalized IPS | Doubly robust |
|---:|---:|---:|---:|---:|
| 0.50 | 0.0369 | 0.0607 | 0.0363 | 0.0376 |
| 0.20 | 0.0559 | 0.1228 | 0.0569 | 0.0562 |
| 0.05 | 0.1199 | 0.2426 | 0.1151 | 0.1331 |

At the last setting, one successful observation of the better action supplies a weight of 18. The simulation also favors a model with a simple response surface. The ranking of estimators can change if the reward regression misses an interaction or the logged probabilities are wrong.

## What clipping buys and what it discards

```mermaid
flowchart TD
    A["Target probability for one action"] --> B{"Logger probability zero?"}
    B -->|Yes| C["Unsupported mass"]
    B -->|No| D["Multiply logger probability by cap"]
    D --> E["Retain the smaller of limit and target"]
    D --> F["Count excess as clipping loss"]
    C --> G["Bound the omitted reward"]
    F --> G
    E --> H["Estimate retained contribution"]
    G --> I["Report endpoint sensitivity"]
    H --> I
```

At cap 0.5 the [Go engine](engines/main.go) raises effective size to 15.85. It also removes 0.53125 of the average target mass. The retained reward estimate is 0.2375. Under a reward range of zero to one, assigning the excluded mass to either endpoint yields 0.2375 and 0.76875. This sensitivity range says nothing about sampling uncertainty in the retained estimate.

The engine also removes each session in turn. At cap two, deleting `s2` changes the estimate by about 0.0518, close to the entire estimated improvement of 0.0625. Inspect the corresponding rows before treating a favorable average as stable. See [the implementation tests](engines/main_test.go) for support and clipping cases.

## When the action changes the next state

In the [tool-use process](sequential/model.py), retrieval costs 0.045, verification costs 0.075 and rejection earns −0.35. Acceptance earns one. The target can spend up to five decisions acquiring evidence before submitting. Rewards are discounted by 0.97.

![Median effective sample size drops from 300 to 61.61 and then 8.40 as the logging policy changes.](figures/effective-sample.svg)

```mermaid
stateDiagram-v2
    [*] --> Empty
    Empty --> Retrieved: Successful retrieval
    Retrieved --> Verified: Successful check
    Empty --> Submitted: Submit without evidence
    Retrieved --> Submitted: Submit after retrieval
    Verified --> Submitted: Submit after checking
    Submitted --> Accepted: Reward one
    Submitted --> Rejected: Loss of 0.35
    Accepted --> [*]
    Rejected --> [*]
```

This sketch follows successful calls. The simulator also models failed calls and evidence loss. The [sequential estimator](sequential/estimate.py) holds out entire episodes, fits action values backward through time and multiplies successive likelihood ratios along each observed prefix. A separate Bellman calculation puts the target return at **0.464991**.

The [recorded experiment](sequential/results.json) compares 250 batches of 300 episodes per setting. Moving immediate submission probability from 0.08 to 0.74 reduces median final effective size from 300 to 8.40. Nominal 95% doubly robust intervals cover the target in 96% of batches at baseline and 82% at maximum shift. Rare long trajectories explain why small estimated standard errors can be misleading. The [study guide](sequential/README.md) derives the population second moment and specifies the episode arrays.

## Debugging a replay

| Symptom | First check |
|---|---|
| A fold lacks an action | Count observations per training action after removing whole sessions. Preserve grouping when changing folds. |
| Self-normalized IPS is null | Inspect whether every sampled action has zero target weight. |
| Results change after sorting rows | Session codes use first appearance. Compare fold assignments and preserve the original order. |
| Numbers disagree across implementations | Run `bash scripts/check.sh` with Rust, Java and Go installed. [Rust](native/check.rs) independently computes IPS and effective size from the exported probabilities and rewards. |
| A repeated batch returns a conflict | Recover the run ID and original payload using the [service guide](docs/operations.md). Assign a fresh ID to changed inputs. |

Read the [assumptions](docs/methods.md), [experiment design](docs/experiment.md), [verification protocol](docs/verification.md), [storage architecture](docs/architecture.md) and [tests](tests) before adapting the evaluator. Known propensities, independent sampling units and an evaluation policy fixed in advance are essential to the interpretation.

## Scope and provenance

The examples are synthetic. They test estimators under stated assumptions and establish no performance claim about a deployed system. The model, audit, experiments and Rust calculation were developed specifically for this project with AI-assisted code and documentation. The local run service, Go client and Java comparison utility follow a shared implementation across the portfolio so each repository can run independently.
