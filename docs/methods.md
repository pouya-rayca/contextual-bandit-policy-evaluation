# Off-policy evaluation of contextual decisions from logged actions

How would a different action distribution change expected reward? Use per-action ridge regressions trained outside each session fold. The doubly robust estimate adds an importance-weighted reward residual to the model’s expectation under the target distribution. Compare with direct, inverse propensity and self-normalized estimates on the same interactions.

## Mathematical model

$$
\hat V=\frac{1}{n}\sum_i\left[\sum_a\pi(a|x_i)\hat q_i(a)+\frac{\pi(a_i|x_i)}{b(a_i|x_i)}(r_i-\hat q_i(a_i))\right]
$$

In a context where the logger chooses an action with probability 0.05 and the target assigns it 0.90, its importance ratio is 18. An observed residual of 0.2 contributes 3.6 before division by the number of decisions. Bounded rewards therefore need not produce a bounded finite-sample estimate.

## Input contract

One row represents one contextual bandit decision. Provide both complete action distributions in the same order, a zero-based sampled action, a scalar reward, numeric context and a session cluster. Folds partition clusters in first-appearance order. Every training fold must contain every action. Overlap is checked per context.

Read the [complete JSON fixture](../examples/input.json) alongside the [input handling code](../policyreplay/model.py). Keep the fixture order when comparing the saved output. If a data transformation changes units, document the conversion before fitting or replaying the model.

## Why this validation design

Calculate the effective sample size of importance weights and the largest target-to-logging ratio over all supported actions. Resample whole clusters with replacement. Each bootstrap replicate divides the total paired score difference by its resampled interaction count.

Check the worst ratio across all actions before examining realized effective size. A dangerous action may never appear in the sampled decisions. The prediction model sees no training examples from the held-out session. Cluster resampling retains all rows from each selected session.

## Cost and failure modes

The target distribution is assumed fixed before evaluation. The bootstrap reuses fitted predictions. Learning a target policy on the same log or evaluating delayed rewards would require a different experimental design.

Assumes known logging probabilities and independent sessions. This estimator does not model sequential effects. A clustered bootstrap of fixed out-of-fold scores omits variability from refitting the nuisance models. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

[Study protocol](experiment.md) · [Cross-language verification](verification.md)
