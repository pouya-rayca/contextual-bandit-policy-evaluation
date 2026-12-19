# When does a tool trace tell us how a different agent would perform?

A logger that submits early rarely observes what happens after an agent
retrieves evidence and checks it. An evaluator may still return a precise
looking number. This experiment measures how often its interval actually
covers the target return when those longer traces become scarce.

Run from the repository root with Python 3.11+ and NumPy. The tests also need pytest.

```bash
python -m sequential --episodes 300 --repeats 250 --seed 314159 --horizon 5 --shifts 0 .6 1
python -m pytest -q sequential/tests
```

[results.json](results.json) contains the default run with NumPy 2.5.5.
Every row comes from **synthetic episodes**. The study measures estimator
behavior under a known data-generating process. It cannot establish the
capabilities of a deployed agent.

## What changes in the experiment?

The agent begins without evidence. Retrieval costs 0.045 and verification
costs 0.075. Submitting earns 1 on acceptance and −0.35 on rejection.
Acceptance probability rises from 0.12 without evidence to 0.50 after
retrieval and 0.94 after verification. Both policies submit on the last
step. After submission, a common deterministic padding action earns zero
and leaves the cumulative weight unchanged. The discount is 0.97.

```mermaid
flowchart LR
    E[Empty] -->|retrieve| R[Retrieved]
    R -->|verify| V[Verified]
    E -->|submit| D{Decision}
    R -->|submit| D
    V -->|submit| D
    D --> A[Accepted]
    D --> X[Rejected]
```

The diagram shows common paths. [model.py](model.py) specifies all transition
probabilities, including failed calls and loss of evidence. At shift zero,
the logger matches the target policy. At shift one, it submits immediately
with probability 0.74, up from 0.08. Intermediate shifts interpolate the
action probabilities at every decision. The target stays fixed.

## Measured error

The Bellman recursion gives an expected return of **0.464991**. Each row
summarizes 250 independent batches of 300 episodes. ESS is the median
effective sample size for the final cumulative weights. DR uses three
folds and one zero-valued pseudo-observation per regression cell.

| Shift | ESS | Direct bias | DR bias ± Monte Carlo SE | Per-decision IS RMSE | DR RMSE | DR 95% coverage |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 300 | −0.0492 | −0.0026 ± 0.0017 | 0.0296 | 0.0264 | 96.0% |
| 0.6 | 61.61 | −0.1276 | 0.0058 ± 0.0040 | 0.0960 | 0.0627 | 92.8% |
| 1 | 8.40 | −0.3776 | −0.0167 ± 0.0334 | 0.5414 | 0.5273 | 82.0% |

At maximum shift, even the estimator with exact action values has an
analytical standard error of 0.3492 per batch. Its mean estimated standard
error is only 0.1700. A small observed bias relative to Monte Carlo error
can coexist with poor interval coverage because rare paths contribute
large errors in a few batches.

## Evaluating your own episodes

```python
import numpy as np
from sequential import Episodes, evaluate, simulate, solve, tool_task

process, target, logger = tool_task(horizon=5, shift=0.6)
sample = simulate(process, logger, n=300, rng=np.random.default_rng(42))
log = Episodes(sample.states, sample.actions, sample.rewards)
scores = evaluate(log, target, logger, discount=0.97, folds=3, seed=7)
print(scores.doubly_robust.mean(), scores.ess, scores.largest_share)
print(solve(process, target, logger).value)  # available in simulation
```

Supply integer state IDs of shape `[N,H+1]`, integer action IDs and finite
rewards of shape `[N,H]`, and policy probabilities of shape `[H,S,A]`.
Episodes must be independent. The state must capture all information
needed to model decisions and transitions. The target must be fixed
before evaluation. Repeated tasks sharing hidden context, changing tool
behavior or unrecorded routing decisions can invalidate these assumptions.

The simulator-free estimator checks logger support in every supplied row.
The oracle can distinguish unreachable rows by propagating target state
occupancy. It also tracks the probability of hitting an unsupported action
at least once. From that step onward it reports zero ESS fraction and
withholds the oracle variance. Zero empirical ESS indicates that no
sampled prefix carries positive weight, even if population support holds.

## How the estimates are computed

A fold holds out complete trajectories. On the remaining episodes, regress
the backed-up reward separately in each time, state and action cell.
Divide the sum by the count plus the penalty. Empty cells receive zero.
Average action values under the target to obtain the value function.
Starting from zero terminal value, repeat backward through the horizon.

For the held-out episode let $W_t$ be the product of target-to-logger
action probability ratios through decision $t$. The direct estimate is
the initial fitted value. The sequential doubly robust score adds a
discounted correction for each observed transition.

$$
D = \hat V_0(S_0) + \sum_{t=0}^{H-1} \gamma^t W_t
\left[R_t + \gamma \hat V_{t+1}(S_{t+1}) - \hat Q_t(S_t,A_t)\right]
$$

With correct propensities the weighted predictions cancel in expectation.
With exact action values each residual has conditional mean zero.
Setting every fitted value to zero gives per-decision importance sampling.
No weight clipping or self-normalization is applied.

For the population calculation initialize $m_0$ with the starting state
distribution. The next vector tracks the second moment of the cumulative
weight in each destination state.

$$
m_{t+1}(s') = \sum_{s,a} m_t(s)\frac{\pi_t(a|s)^2}{b_t(a|s)}P(s'|s,a)
$$

Omit zero-target actions. Under overlap the asymptotic ESS fraction is
the reciprocal of the sum of this vector. For the exact action values,
successive weighted residuals are uncorrelated. The oracle variance starts
with the variance of the initial value and adds the terms in the recursion
above multiplied by the squared Bellman residual and $\gamma^{2t}$ before
summing over destinations. The tests independently enumerate all paths
of a two-state process to check these identities.

Each reported nominal interval uses the episode score standard deviation
divided by the square root of the episode count and a normal critical
value. Fold estimates share training data, so coverage is an empirical
diagnostic. The direct estimator omits this interval because the spread
of predictions misses regression uncertainty. The report includes Wilson
intervals for coverage across independent batches and Monte Carlo standard
errors for bias. Those quantities describe repeatability of this simulation.
