"""Small exact path spaces catch discount, indexing and propensity mistakes."""

import itertools
import json
import sys

import numpy as np
import pytest

from sequential import Episodes, Process, evaluate, simulate, solve, tool_task
from sequential.__main__ import main


def enumerate_paths(model, policy):
    states, actions, rewards, mass = [], [], [], []
    h, s, a = policy.shape
    for path in itertools.product(range(s), repeat=h + 1):
        for choices in itertools.product(range(a), repeat=h):
            probability = model.initial[path[0]]
            r = []
            for t, act in enumerate(choices):
                edge = path[t], act, path[t + 1]
                probability *= policy[t, path[t], act] * model.transition[edge]
                r.append(model.reward[edge])
            states.append(path)
            actions.append(choices)
            rewards.append(r)
            mass.append(probability)
    return Episodes(np.array(states), np.array(actions), np.array(rewards)), np.array(
        mass
    )


@pytest.mark.parametrize("gamma", [0.0, 0.61, 1.0])
def test_dynamic_program_matches_exhaustive_path_measure(gamma):
    process = Process(
        [0.3, 0.7],
        [[[0.25, 0.75], [0.7, 0.3]], [[0.8, 0.2], [0.6, 0.4]]],
        [[[2, -3], [0, 2]], [[1, 4], [0.5, -1]]],
        gamma,
    )
    pi = np.array([[[0.3, 0.7], [0.2, 0.8]], [[0.9, 0.1], [0.6, 0.4]]])
    b = 1 - pi
    _, target_mass = enumerate_paths(process, pi)
    log, mass = enumerate_paths(process, b)
    truth = solve(process, pi, b)
    expected = target_mass @ (log.rewards @ np.array([1.0, gamma]))
    assert truth.value == pytest.approx(expected)
    assert truth.ess_fraction[-1] == pytest.approx(1 / np.sum(target_mass**2 / mass))
    for q in (truth.q, np.arange(pi.size).reshape(pi.shape)):
        scores = evaluate(log, pi, b, gamma, fixed_q=q)
        assert mass @ scores.per_decision == pytest.approx(expected)
        assert mass @ scores.doubly_robust == pytest.approx(expected)
        if q is truth.q:
            assert mass @ (scores.doubly_robust - expected) ** 2 == pytest.approx(
                truth.dr_variance
            )
    # Exact Q also removes bias when the supplied propensities are wrong.
    misspecified = evaluate(log, pi, pi, gamma, fixed_q=truth.q)
    assert mass @ misspecified.doubly_robust == pytest.approx(expected)


def test_lost_support_counts_each_path_once():
    m = Process([1], [[[1], [1]]], [[[2], [1]]], 1.0)
    pi = np.tile([0.5, 0.5], (3, 1, 1))
    b = np.tile([1.0, 0.0], (3, 1, 1))
    truth = solve(m, pi, b)
    np.testing.assert_allclose(truth.unsupported_mass, [0.5, 0.75, 0.875])
    assert truth.dr_variance is None
    with pytest.raises(ValueError, match="support"):
        evaluate(simulate(m, b, 10, np.random.default_rng(42)), pi, b)


def test_holdout_labels_do_not_leak_into_fits():
    model, pi, b = tool_task()
    log = simulate(model, b, 61, np.random.default_rng(11))
    seed = 12
    held = np.array_split(np.random.default_rng(seed).permutation(61), 3)[1]
    before = evaluate(log, pi, b, seed=seed)
    log.rewards[held] += 100
    after = evaluate(log, pi, b, seed=seed)
    np.testing.assert_array_equal(before.direct[held], after.direct[held])
    assert not np.allclose(before.direct, after.direct)


def test_single_step_cross_fit_hand_calculation():
    policy = np.ones((1, 1, 1))
    log = Episodes(np.zeros((2, 2), int), np.zeros((2, 1), int), np.array([[2], [6]]))
    scores = evaluate(log, policy, policy, folds=2, penalty=1.0)
    np.testing.assert_allclose(scores.direct, [3, 1])
    np.testing.assert_allclose(scores.doubly_robust, [2, 6])


def test_no_observed_overlap_is_reported():
    pi = np.array([[[1.0, 0.0]]])
    log = Episodes(np.zeros((4, 2), int), np.ones((4, 1), int), np.ones((4, 1)))
    scores = evaluate(log, pi, np.full_like(pi, 0.5))
    assert scores.ess[0] == scores.mean_weight[0] == scores.largest_share[0] == 0
    with pytest.raises(ValueError, match="zero probability"):
        evaluate(log, pi, pi)


def test_on_policy_reduces_to_sample_return():
    m, pi, b = tool_task(7, 0)
    log = simulate(m, b, 40, np.random.default_rng(2))
    scores = evaluate(log, pi, b, m.discount, fixed_q=np.zeros_like(pi))
    np.testing.assert_allclose(
        scores.doubly_robust, log.rewards @ (m.discount ** np.arange(7))
    )
    np.testing.assert_allclose(scores.ess, 40)
    np.testing.assert_allclose(scores.largest_share, 1 / 40)


@pytest.mark.parametrize("bad", [-1, 5])
def test_index_validation(bad):
    m, pi, b = tool_task()
    log = simulate(m, b, 10, np.random.default_rng(4))
    log.states[-1, -1] = bad
    with pytest.raises(ValueError, match="index"):
        evaluate(log, pi, b)


def test_cli_reproducibility(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["sequential", "--episodes", "10", "--repeats", "3"]
    )
    main()
    first = capsys.readouterr().out
    main()
    assert first == capsys.readouterr().out
    rows = json.loads(first)["experiments"]
    assert rows[0]["target_value"] == rows[-1]["target_value"]
    assert rows[0]["exact_oracle_se"] < rows[-1]["exact_oracle_se"]


def test_unreachable_rows_only_block_model_free_audit():
    m = Process([1, 0], [[[1, 0], [1, 0]], [[0, 1], [0, 1]]], np.zeros((2, 2, 2)), 0.9)
    pi = np.full((2, 2, 2), 0.5)
    b = pi.copy()
    b[:, 1, :] = [1, 0]
    oracle = solve(m, pi, b)
    np.testing.assert_array_equal(oracle.occupancy, [[1.0, 0.0]] * 3)
    np.testing.assert_array_equal(oracle.unsupported_mass, [0, 0])
    np.testing.assert_array_equal(oracle.ess_fraction, [1, 1])
    with pytest.raises(ValueError, match="support"):
        evaluate(simulate(m, b, 10, np.random.default_rng(42)), pi, b)


def test_absorbing_states_have_no_future_cost_or_weight_drift():
    m, pi, b = tool_task(10, 1)
    oracle = solve(m, pi, b)
    np.testing.assert_array_equal(oracle.v[:, 3:], 0.0)
    np.testing.assert_array_equal(pi[:, 3:], b[:, 3:])
    np.testing.assert_allclose(oracle.occupancy[-1, 3:].sum(), 1.0)
