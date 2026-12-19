"""Offline estimators using independent episodes and known logging policies."""

from dataclasses import dataclass

import numpy as np

from .model import policies


@dataclass(frozen=True)
class Scores:
    direct: np.ndarray
    per_decision: np.ndarray
    doubly_robust: np.ndarray
    ess: np.ndarray
    largest_share: np.ndarray
    mean_weight: np.ndarray


def _fit(log, training, pi, discount, penalty):
    """Fitted policy evaluation with a zero prior on each time/state/action cell."""
    h, states, actions = pi.shape
    q = np.zeros(pi.shape)
    v = np.zeros(states)
    for t in reversed(range(h)):
        cell = log.states[training, t].astype(int) * actions + log.actions[
            training, t
        ].astype(int)
        y = log.rewards[training, t] + discount * v[log.states[training, t + 1]]
        counts = np.bincount(cell, minlength=states * actions)
        total = np.bincount(cell, weights=y, minlength=states * actions)
        np.divide(total, counts + penalty, out=q[t].reshape(-1), where=counts > 0)
        v = (pi[t] * q[t]).sum(axis=1)
    return q


def evaluate(
    log, target, logger, discount=1.0, *, folds=3, seed=0, penalty=1.0, fixed_q=None
):
    """Return one score per episode, preserving input order.

    fixed_q bypasses fitting and must be independent of these episodes. A
    simulator-free audit requires positivity in all policy rows supplied.
    """
    pi, b = policies(target, logger)
    log.validate(pi.shape)
    if np.any((pi > 0) & (b == 0)):
        raise ValueError("logger lacks support for a target action")
    if not 0 <= discount <= 1 or not np.isfinite(penalty) or penalty < 0:
        raise ValueError("invalid discount or penalty")
    n, h = log.actions.shape
    t = np.arange(h)
    idx = t, log.states[:, :-1], log.actions
    if np.any(b[idx] == 0):
        raise ValueError("logged action has zero probability")
    with np.errstate(over="raise", invalid="raise"):
        weights = np.cumprod(pi[idx] / b[idx], axis=1)
    powers = discount**t
    pdis = (weights * powers * log.rewards).sum(axis=1)
    direct = np.empty(n)
    dr = np.empty(n)
    if fixed_q is None:
        if not isinstance(folds, int) or not 2 <= folds <= n:
            raise ValueError("expected 2 <= folds <= episodes")
        groups = np.array_split(np.random.default_rng(seed).permutation(n), folds)
    else:
        fixed_q = np.asarray(fixed_q, dtype=float)
        if fixed_q.shape != pi.shape or not np.isfinite(fixed_q).all():
            raise ValueError("fixed_q must be finite and match target shape")
        groups = [np.arange(n)]
    for held in groups:
        q = fixed_q
        if q is None:
            train = np.ones(n, dtype=bool)
            train[held] = False
            q = _fit(log, train, pi, discount, penalty)
        v = np.vstack(((q * pi).sum(axis=-1), np.zeros(pi.shape[1])))
        s = log.states[held]
        direct[held] = v[0, s[:, 0]]
        residual = (
            log.rewards[held]
            + discount * v[t + 1, s[:, 1:]]
            - q[t, s[:, :-1], log.actions[held]]
        )
        dr[held] = direct[held] + (weights[held] * powers * residual).sum(axis=1)
    # Normalize before squaring to avoid overflow in the ESS denominator.
    peak = weights.max(axis=0)
    scaled = np.divide(weights, peak, out=np.zeros_like(weights), where=peak > 0)
    total = scaled.sum(axis=0)
    share = np.divide(1.0, total, out=np.zeros(h), where=total > 0)
    ess = np.divide(total**2, (scaled**2).sum(axis=0), out=np.zeros(h), where=total > 0)
    return Scores(direct, pdis, dr, ess, share, peak * (total / n))
