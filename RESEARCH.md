# How far can the target policy move before overlap becomes costly?

[Project overview](README.md) · [Baseline report](examples/report.json) · [Method notes](docs/methods.md) · [Model tests](tests/test_model.py)

## Follow a path of policies

In each [logged context](examples/input.json), give fraction α of the action probability mass to the proposed distribution and the remainder to the logging distribution. Keep the recorded actions, outcomes, groups and fitted reward model inputs fixed. No new outcomes are generated.

| α | IPS value | Doubly robust value | Effective rows | Largest ratio |
|---:|---:|---:|---:|---:|
| 0 | 0.5000 | 0.5000 | 16.00 | 1.00 |
| 0.25 | 0.5156 | 0.5156 | 15.72 | 1.15 |
| 0.50 | 0.5313 | 0.5313 | 14.94 | 1.30 |
| 0.75 | 0.5469 | 0.5469 | 13.79 | 1.45 |
| 1 | 0.5625 | 0.5625 | 12.45 | 1.60 |

Under this mixture each importance weight is affine in α. The IPS estimate must therefore follow a straight line. The doubly robust estimate also has this property when the fitted reward predictions stay fixed. Their numerical agreement here depends on the fixture.

## Reproduce the comparison

After [installing the project](README.md#run-the-study), run this block from the repository root. It works on copies of the synthetic fixture and leaves the original files unchanged.

```sh
python - <<'PYTHON'
import json
from copy import deepcopy
from pathlib import Path
from policyreplay.model import analyze
from policyreplay.audit import audit

data = json.loads(Path("examples/input.json").read_text())
for scale in (0, 0.25, 0.5, 0.75, 1):
    d = deepcopy(data)
    for row in d["log"]:
        row["target"] = [(1 - scale) * p + scale * q
                         for p, q in zip(row["logging"], row["target"])]
    result = analyze(d)
    check = audit(d, result)
    print(scale, result["ips"], result["doubly_robust"], check["effective_size"],
          check["worst_ratio"])
PYTHON
```

## A deployment decision needs more than the slope

The weight diagnostic divides the squared sum of weights by the sum of squared weights. It describes concentration over rows. The [example report](examples/report.json) has only eight session clusters. Its resampled change interval spans both signs, from −0.1375 to 0.2125 at the full target.

For other logs, check every positive target action against the logging distribution, including actions absent from the sample. This estimator rejects a support violation. Mixing an unsupported target with the logger at any strictly positive α still leaves positive mass on the unsupported action.

If clipping is part of the analysis, use the [mass accounting study](docs/advanced-engine.md) to separate missing support from weight lost through the chosen cap.

## Trace the calculation

[Model](policyreplay/model.py) · [Audit](policyreplay/audit.py) · [Audit tests](tests/test_audit.py) · [Controlled experiment](policyreplay/experiment.py)

## Related experiment

[Cross-fitted policy evaluation over complete episodes](sequential/README.md)

The [sequential experiment](sequential/results.json) compares policy estimates with an exact finite-horizon return. As the simulated logging policy shifted, median effective sample size fell from 300 to 8.4. Coverage of the nominal 95% doubly robust interval fell from 96% to 82%.
