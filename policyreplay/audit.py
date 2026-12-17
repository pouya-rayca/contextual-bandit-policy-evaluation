"""Calculate the effective sample size of importance weights and the largest target-to-logging ratio over all supported actions. Resample whole clusters with replacement. Each bootstrap replicate divides the total paired score difference by its resampled interaction count."""

import numpy as np

from .model import load


def audit(data, result):
    _, y, _, log, target, g = load(data)
    delta = np.array(result["scores"]) - y
    w = np.array(result["weights"])
    ratio = np.divide(target, log, out=np.zeros_like(log), where=log > 0)
    counts = np.bincount(g)
    totals = np.bincount(g, weights=delta)
    rng = np.random.default_rng(data.get("seed", 0))
    n = data.get("draws", 1000)
    if type(n) != int or not 1 <= n <= 100000:
        raise ValueError("invalid draws")
    replicates = []
    for _ in range(n):
        ids = rng.integers(len(counts), size=len(counts))
        replicates.append(totals[ids].sum() / counts[ids].sum())
    return {
        "effective_size": float(w.sum() ** 2 / (w @ w)) if w.any() else 0.0,
        "worst_ratio": float(ratio.max()),
        "clusters": len(counts),
        "estimated_change": float(delta.mean()),
        "interval": np.quantile(replicates, [0.025, 0.975]).tolist(),
    }
