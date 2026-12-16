"""Run a seeded demonstration on synthetic observations."""

import argparse
import csv
import sys
from math import log
from random import Random

from .detectors import detect_mean_shift, detect_variance_shift


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--trace", action="store_true", help="write all log scores as CSV"
    )


def run(args: argparse.Namespace) -> None:
    threshold = 200.0  # Illustrative only, not calibrated to a false-alarm target.
    change = 41  # First post-change observation (one-based).
    rng = Random(12)
    noise = [rng.gauss(0, 1) for _ in range(100)]
    datasets = (
        (
            "mean shift",
            [x + (2 if t >= change else 0) for t, x in enumerate(noise, 1)],
            change,
        ),
        (
            "variance shift",
            [x * (3 if t >= change else 1) for t, x in enumerate(noise, 1)],
            change,
        ),
        ("mean control", noise, None),
        ("variance control", noise, None),
    )
    writer = csv.writer(sys.stdout) if args.trace else None
    if writer:
        writer.writerow(
            [
                "scenario",
                "observation",
                "value",
                "log_score",
                "log_threshold",
                "change",
                "alarm",
            ]
        )
    for name, observations, first_changed in datasets:
        if name.startswith("mean"):
            result = detect_mean_shift(
                observations, mean=0, sd=1, shift=2, threshold=threshold
            )
        else:
            result = detect_variance_shift(
                observations, mean=0, sd=1, sd_ratio=3, threshold=threshold
            )
        if writer:
            for t, (x, score) in enumerate(zip(observations, result.log_scores), 1):
                writer.writerow(
                    [
                        name,
                        t,
                        x,
                        score,
                        log(threshold),
                        int(t == first_changed),
                        int(t == result.alarm),
                    ]
                )
        else:
            if result.alarm is None:
                status = "no alarm"
            elif first_changed is None or result.alarm < first_changed:
                status = f"false alarm at {result.alarm}"
            else:
                status = (
                    f"alarm at {result.alarm} (delay {result.alarm - first_changed})"
                )
            print(f"{name}: change={first_changed}, threshold={threshold:g}, {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
