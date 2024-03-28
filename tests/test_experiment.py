import numpy as np

from policyreplay.experiment import experiment, simulate


def test_logger():
    for r in simulate(np.random.default_rng(9), 0.1, 100)["log"]:
        arm = r["context"][0]
        assert r["logging"][arm] == 0.1
        assert r["target"][arm] == 0.9


def test_variance_growth():
    rows = experiment()["rows"]
    assert rows[0]["errors"]["ips"]["rmse"] < rows[-1]["errors"]["ips"]["rmse"]
