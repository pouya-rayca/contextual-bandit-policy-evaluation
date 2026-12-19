"""Finite-state tool interactions, trajectory sampling and population benchmarks."""

from dataclasses import dataclass

import numpy as np


def probabilities(values, name):
    x = np.asarray(values, dtype=float)
    if x.ndim == 0 or not x.size or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError(f"{name} must be a nonempty nonnegative probability array")
    if not np.allclose(x.sum(axis=-1), 1, atol=1e-12, rtol=0):
        raise ValueError(f"{name} rows must sum to one")
    return x


def policies(target, logger):
    pi = probabilities(target, "target")
    b = probabilities(logger, "logger")
    if pi.ndim != 3 or b.shape != pi.shape:
        raise ValueError("policies must have identical (time, state, action) shapes")
    return pi, b


@dataclass(frozen=True)
class Process:
    initial: np.ndarray
    transition: np.ndarray
    reward: np.ndarray
    discount: float

    def __post_init__(self):
        mu = probabilities(self.initial, "initial")
        p = probabilities(self.transition, "transition")
        r = np.asarray(self.reward, dtype=float)
        if (
            mu.ndim != 1
            or p.ndim != 3
            or (p.shape[0], p.shape[2]) != (mu.size, mu.size)
        ):
            raise ValueError("expected initial[S] and transition[S,A,S]")
        if r.shape != p.shape or not np.isfinite(r).all():
            raise ValueError("expected finite transition rewards[S,A,S]")
        if not 0 <= self.discount <= 1:
            raise ValueError("discount outside [0,1]")
        object.__setattr__(self, "initial", mu)
        object.__setattr__(self, "transition", p)
        object.__setattr__(self, "reward", r)


@dataclass(frozen=True)
class Episodes:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray

    def validate(self, shape):
        horizon, states, actions = shape
        if (
            self.actions.ndim != 2
            or not self.actions.size
            or self.actions.shape[1] != horizon
        ):
            raise ValueError("expected actions[N,H]")
        if self.states.shape != (len(self.actions), horizon + 1):
            raise ValueError("expected states[N,H+1]")
        if (
            self.rewards.shape != self.actions.shape
            or not np.isfinite(self.rewards).all()
        ):
            raise ValueError("expected finite rewards[N,H]")
        for x, limit in [(self.states, states), (self.actions, actions)]:
            if x.dtype.kind not in "iu" or np.any((x < 0) | (x >= limit)):
                raise ValueError("invalid state or action index")


def _sample(rows, rng):
    # Exclude the last cut to absorb roundoff and skip zero-probability prefixes.
    cuts = rows.cumsum(axis=1)[:, :-1]
    return (rng.random((len(rows), 1)) >= cuts).sum(axis=1)


def simulate(process, logger, n, rng):
    b = probabilities(logger, "logger")
    if b.ndim != 3 or b.shape[1:] != process.transition.shape[:2] or n < 1:
        raise ValueError("incompatible logger or sample size")
    horizon = len(b)
    s = np.empty((n, horizon + 1), dtype=int)
    a = np.empty((n, horizon), dtype=int)
    r = np.empty_like(a, dtype=float)
    s[:, 0] = rng.choice(len(process.initial), size=n, p=process.initial)
    for t in range(horizon):
        a[:, t] = _sample(b[t, s[:, t]], rng)
        idx = s[:, t], a[:, t]
        s[:, t + 1] = _sample(process.transition[idx], rng)
        r[:, t] = process.reward[*idx, s[:, t + 1]]
    return Episodes(s, a, r)


@dataclass(frozen=True)
class Oracle:
    value: float
    q: np.ndarray
    v: np.ndarray
    occupancy: np.ndarray
    unsupported_mass: np.ndarray
    ess_fraction: np.ndarray
    dr_variance: float | None


def solve(process, target, logger):
    """Compute target value and population diagnostics without sampling.

    ESS fractions are asymptotic. A zero marks missing support. Variance is for
    one episode scored using exact conditional values and known propensities.
    """
    pi, b = policies(target, logger)
    h, s, a = pi.shape
    p, g = process.transition, process.discount
    if p.shape[:2] != (s, a):
        raise ValueError("incompatible process and policies")
    v = np.zeros((h + 1, s))
    q = np.empty_like(pi)
    residual_var = np.empty_like(pi)
    for t in reversed(range(h)):
        backup = process.reward + g * v[t + 1]
        q[t] = (p * backup).sum(axis=-1)
        v[t] = (pi[t] * q[t]).sum(axis=1)
        residual_var[t] = (p * (backup - q[t, :, :, None]) ** 2).sum(axis=-1)
    value = process.initial @ v[0]
    variance = process.initial @ (v[0] - value) ** 2
    occupancy = np.empty((h + 1, s))
    occupancy[0] = process.initial
    surviving = process.initial
    moment = process.initial
    lost = np.zeros(h)
    ess = np.zeros(h)
    missing = 0.0
    for t in range(h):
        joint = occupancy[t, :, None] * pi[t]
        occupancy[t + 1] = np.einsum("sa,sak->k", joint, p)
        # Each first unsupported decision removes its path exactly once.
        covered = surviving[:, None] * pi[t]
        missing += covered[b[t] == 0].sum()
        lost[t] = missing
        surviving = np.einsum("sa,sak->k", covered * (b[t] > 0), p)
        if missing:
            continue
        second = np.divide(
            moment[:, None] * pi[t] ** 2, b[t], out=np.zeros_like(b[t]), where=b[t] > 0
        )
        moment = np.einsum("sa,sak->k", second, p)
        ess[t] = 1 / moment.sum()
        variance += g ** (2 * t) * (second * residual_var[t]).sum()
    return Oracle(
        float(value), q, v, occupancy, lost, ess, None if missing else float(variance)
    )


def tool_task(horizon=5, shift=0.6):
    """Retrieve evidence, verify it or submit. Submission ends the episode."""
    if horizon < 1 or not 0 <= shift <= 1:
        raise ValueError("positive horizon and shift in [0,1] required")
    # States are empty, retrieved, verified, accepted, rejected.
    p = np.zeros((5, 3, 5))
    p[:3, 0, :3] = [[0.24, 0.76, 0], [0.12, 0.88, 0], [0, 0.2, 0.8]]
    p[:3, 1, :3] = [[0.94, 0.06, 0], [0.07, 0.2, 0.73], [0, 0.03, 0.97]]
    p[:3, 2, 3:] = [[0.12, 0.88], [0.5, 0.5], [0.94, 0.06]]
    p[3, :, 3] = p[4, :, 4] = 1.0
    r = np.zeros_like(p)
    r[:3, 0] = -0.045
    r[:3, 1] = -0.075
    r[:3, 2, 3:] = [1.0, -0.35]
    process = Process([1, 0, 0, 0, 0], p, r, 0.97)
    pi = np.tile(
        [
            [0.86, 0.06, 0.08],
            [0.06, 0.81, 0.13],
            [0.02, 0.04, 0.94],
            [0, 0, 1],
            [0, 0, 1],
        ],
        (horizon, 1, 1),
    )
    pi[-1, :3] = [0, 0, 1]
    shortcut = pi.copy()
    shortcut[:-1, :3] = [[0.17, 0.09, 0.74], [0.1, 0.12, 0.78], [0.07, 0.15, 0.78]]
    return process, pi, (1 - shift) * pi + shift * shortcut
