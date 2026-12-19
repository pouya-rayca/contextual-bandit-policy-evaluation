"""Reproducible finite-sample error and interval calibration study."""

import numpy as np

from .estimate import evaluate
from .model import simulate, solve, tool_task


def summarize(estimates, standard_errors, truth, *, report_interval=True):
    error = np.asarray(estimates) - truth
    se = np.asarray(standard_errors)
    spread = error.std(ddof=1)
    summary = {
        "bias": float(error.mean()),
        "bias_mcse": float(spread / np.sqrt(len(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "sampling_sd": float(spread),
    }
    # The direct predictions share fitted models. Their within-batch spread
    # cannot quantify uncertainty in the regression used to create them.
    if report_interval:
        z = 1.959963984540054
        n = len(error)
        coverage = float(np.mean(np.abs(error) <= z * se))
        center = (coverage + z**2 / (2 * n)) / (1 + z**2 / n)
        radius = (
            z
            * np.sqrt(coverage * (1 - coverage) / n + z**2 / (4 * n**2))
            / (1 + z**2 / n)
        )
        summary.update(
            mean_nominal_se=float(se.mean()),
            coverage_95=coverage,
            coverage_wilson_95=[float(center - radius), float(center + radius)],
        )
    return summary


def experiment(
    *, episodes=300, repeats=250, horizon=5, seed=314159, shifts=(0.0, 0.6, 1.0)
):
    if episodes < 3 or repeats < 2:
        raise ValueError("use at least three episodes and two independent repetitions")
    streams = np.random.SeedSequence(seed).spawn(len(shifts))
    results = []
    for shift, stream in zip(shifts, streams, strict=True):
        process, pi, b = tool_task(horizon, shift)
        truth = solve(process, pi, b)
        rng = np.random.default_rng(stream)
        methods = {
            name: ([], [])
            for name in ("direct", "per_decision", "doubly_robust", "oracle_dr")
        }
        empirical_ess, shares = [], []
        for _ in range(repeats):
            log = simulate(process, b, episodes, rng)
            scores = evaluate(
                log, pi, b, process.discount, seed=int(rng.integers(2**32))
            )
            oracle = evaluate(log, pi, b, process.discount, fixed_q=truth.q)
            empirical_ess.append(scores.ess)
            shares.append(scores.largest_share)
            for name, (means, errors) in methods.items():
                samples = (
                    oracle.doubly_robust
                    if name == "oracle_dr"
                    else getattr(scores, name)
                )
                means.append(float(samples.mean()))
                errors.append(float(samples.std(ddof=1) / np.sqrt(episodes)))
        results.append(
            {
                "shift": shift,
                "target_value": truth.value,
                "exact_oracle_se": float(np.sqrt(truth.dr_variance / episodes)),
                "population_ess_fraction": truth.ess_fraction.tolist(),
                "median_ess": np.median(empirical_ess, axis=0).tolist(),
                "p95_largest_share": np.quantile(shares, 0.95, axis=0).tolist(),
                "methods": {
                    name: summarize(
                        *stats, truth.value, report_interval=name != "direct"
                    )
                    for name, stats in methods.items()
                },
            }
        )
    return {
        "episodes": episodes,
        "repeats": repeats,
        "horizon": horizon,
        "seed": seed,
        "experiments": results,
    }
