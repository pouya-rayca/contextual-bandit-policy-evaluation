import argparse
import json

from .study import experiment


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate tool use across logging policies"
    )
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=250)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--shifts", type=float, nargs="+", default=[0.0, 0.6, 1.0])
    args = parser.parse_args()
    try:
        report = experiment(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
