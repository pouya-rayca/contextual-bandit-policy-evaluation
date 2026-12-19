"""Cross-fitted policy evaluation for a discrete contextual bandit."""

import numpy as np


def load(data):
    rows = data["log"]
    if not rows:
        raise ValueError("empty log")
    x = np.asarray([r["context"] for r in rows], float)
    y = np.asarray([r["reward"] for r in rows], float)
    a = np.asarray([r["action"] for r in rows])
    if (
        x.ndim != 2
        or y.shape != (len(rows),)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid observations")
    log, tgt = [np.asarray([r[k] for r in rows], float) for k in ("logging", "target")]
    if log.ndim != 2 or log.shape != tgt.shape or log.shape[1] < 2:
        raise ValueError("policy shape")
    for p in (log, tgt):
        if np.any(p < 0) or not np.allclose(p.sum(1), 1, atol=1e-9, rtol=0):
            raise ValueError("invalid probabilities")
    if (
        a.dtype.kind not in "iu"
        or a.ndim != 1
        or np.any(a < 0)
        or np.any(a >= log.shape[1])
    ):
        raise ValueError("invalid action")
    if np.any((tgt > 0) & (log == 0)) or np.any(log[np.arange(len(y)), a] <= 0):
        raise ValueError("logging support violation")
    ids = {}
    groups = np.array([ids.setdefault(r["cluster"], len(ids)) for r in rows])
    return x, y, a, log, tgt, groups


def cross_fit(x, y, a, groups, k, folds, penalty):
    if type(folds) != int or not 2 <= folds <= len(np.unique(groups)):
        raise ValueError("invalid cluster fold count")
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("invalid penalty")
    q = np.empty((len(x), k))
    for f in range(folds):
        test = groups % folds == f
        for arm in range(k):
            train = (a == arm) & ~test
            if not train.any():
                raise ValueError(f"fold {f} lacks action {arm} in training")
            center = x[train].mean(0)
            base = y[train].mean()
            z = x[train] - center
            weights = np.linalg.solve(
                z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y[train] - base)
            )
            q[test, arm] = base + (x[test] - center) @ weights
    return q


def analyze(data):
    x, y, a, log, target, g = load(data)
    q = cross_fit(
        x, y, a, g, log.shape[1], data.get("folds", 2), data.get("penalty", 1)
    )
    ix = np.arange(len(y)), a
    w = target[ix] / log[ix]
    baseline = (target * q).sum(1)
    score = baseline + w * (y - q[ix])
    return {
        "observed": float(y.mean()),
        "direct": float(baseline.mean()),
        "ips": float(w @ y / len(y)),
        "snips": float(w @ y / w.sum()) if w.sum() > 0 else None,
        "doubly_robust": float(score.mean()),
        "scores": score.tolist(),
        "weights": w.tolist(),
    }
