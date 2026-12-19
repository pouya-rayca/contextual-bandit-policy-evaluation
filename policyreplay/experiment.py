"""Measure estimator error as action overlap deteriorates."""

import json

import numpy as np

from .model import analyze


def simulate(rng, probability, n):
    rows = []
    for i in range(n):
        context = i % 2
        action = context if rng.random() < probability else 1 - context
        reward = float(rng.random() < (0.8 if action == context else 0.2))

        def policy(p, context=context):
            return [p, 1 - p] if context == 0 else [1 - p, p]

        rows.append(
            {
                "cluster": i,
                "action": action,
                "context": [context],
                "logging": policy(probability),
                "target": policy(0.9),
                "reward": reward,
            }
        )
    return {"log": rows, "folds": 5, "penalty": 0.1}


def experiment():
    rng = np.random.default_rng(110)
    truth = 0.9 * 0.8 + 0.1 * 0.2
    rows = []
    for p in [0.5, 0.2, 0.05]:
        reports = [analyze(simulate(rng, p, 200)) for _ in range(100)]
        metrics = {}
        for key in ["direct", "ips", "snips", "doubly_robust"]:
            error = np.array([r[key] for r in reports]) - truth
            metrics[key] = {
                "bias": float(np.mean(error)),
                "rmse": float(np.sqrt(np.mean(error**2))),
            }
        rows.append({"better_action_probability": p, "errors": metrics})
    return {"truth": truth, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True, allow_nan=False, indent=2))
