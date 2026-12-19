import pytest

from policyreplay.audit import audit
from policyreplay.model import analyze


@pytest.mark.parametrize("p", [0.5, 0.8])
def test_balanced_clusters(p):
    d = {
        "draws": 20,
        "log": [
            {
                "cluster": i // 2,
                "action": i % 2,
                "context": [0],
                "logging": [0.5, 0.5],
                "target": [1 - p, p],
                "reward": i % 2,
            }
            for i in range(8)
        ],
    }
    r = audit(d, analyze(d))
    assert r["interval"] == pytest.approx([p - 0.5] * 2)
    assert r["effective_size"] == pytest.approx(4 / (p**2 + (1 - p) ** 2))
