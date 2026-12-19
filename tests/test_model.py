import pytest

from policyreplay.model import analyze


def sample():
    return {
        "log": [
            {
                "cluster": i // 2,
                "action": i % 2,
                "context": [1],
                "logging": [0.5, 0.5],
                "target": [0.25, 0.75],
                "reward": i % 2,
            }
            for i in range(8)
        ]
    }


def test_known_rewards():
    r = analyze(sample())
    for key in ["ips", "snips", "direct", "doubly_robust"]:
        assert r[key] == pytest.approx(0.75)


@pytest.mark.parametrize(
    "bad",
    [
        {"action": 2},
        {"logging": [1, 0]},
        {"target": [0.1, 0.1]},
        {"reward": float("nan")},
    ],
)
def test_bad_row(bad):
    d = sample()
    d["log"][0].update(bad)
    with pytest.raises(ValueError):
        analyze(d)


def test_no_sample_overlap():
    d = sample()
    for r in d["log"]:
        r["target"] = [r["action"], 1 - r["action"]]
    assert analyze(d)["snips"] is None


def test_missing_arm():
    d = sample()
    for r in d["log"]:
        r["action"] = 0
    with pytest.raises(ValueError, match="lacks action"):
        analyze(d)
