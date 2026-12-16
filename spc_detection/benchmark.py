"""Run a seeded finite-horizon Gaussian simulation and write the results as CSV."""

import argparse
import csv
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from math import log, sqrt
from random import Random
from statistics import median

from .detectors import detect_mean_shift, detect_variance_shift

HORIZON = 120
CHANGE = 41
THRESHOLDS = (50, 200, 800)
TRIALS = 2_000
SEED = 20261216


@dataclass
class Counts:
    before_change: int = 0
    false_alarms: int = 0
    delays: list[int] = field(default_factory=list)

    def observe(self, alarm: int | None, change: int | None) -> None:
        if alarm is None:
            return
        if change is None:
            self.false_alarms += 1
        elif alarm < change:
            self.before_change += 1
        else:
            self.delays.append(alarm - change)


def _alarms(
    trace: Iterable[float], log_thresholds: tuple[float, ...]
) -> list[int | None]:
    """Find first crossings in one scan of the trace, for ascending thresholds."""
    alarms: list[int | None] = [None] * len(log_thresholds)
    i = 0
    for t, score in enumerate(trace, start=1):
        while i < len(alarms) and score >= log_thresholds[i]:
            alarms[i] = t
            i += 1
        if i == len(alarms):
            break
    return alarms


def _rate(count: int, n: int) -> tuple[str, str, str]:
    """Rate and 95% Wilson binomial limits, as percentages for the CSV."""
    if n == 0:
        return "", "", ""
    p = count / n
    z = 1.959963984540054
    z2 = z * z
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    radius = z * sqrt(p * (1 - p) / n + z2 / (4 * n**2)) / (1 + z2 / n)
    return (
        f"{100 * p:.3f}",
        f"{100 * max(0.0, center - radius):.3f}",
        f"{100 * min(1.0, center + radius):.3f}",
    )


def _rows(trials: int, seed: int) -> Iterator[tuple]:
    # Both detectors assume their matched alternative, even on the weaker scenario.
    scenarios = (
        ("mean", "baseline", None, 0.0),
        ("mean", "weaker", CHANGE, 1.0),
        ("mean", "matched", CHANGE, 2.0),
        ("variance", "baseline", None, 1.0),
        ("variance", "weaker", CHANGE, 1.5),
        ("variance", "matched", CHANGE, 3.0),
    )
    log_thresholds = tuple(map(log, THRESHOLDS))
    counts = [[Counts() for _ in THRESHOLDS] for _ in scenarios]
    rng = Random(seed)
    for _ in range(trials):
        baseline = [rng.gauss(0, 1) for _ in range(HORIZON)]
        for (detector, _, change, effect), group in zip(scenarios, counts):
            observations = baseline
            if change is not None:
                before, after = baseline[: change - 1], baseline[change - 1 :]
                if detector == "mean":
                    observations = before + [x + effect for x in after]
                else:
                    observations = before + [x * effect for x in after]
            if detector == "mean":
                result = detect_mean_shift(
                    observations, mean=0, sd=1, shift=2, threshold=THRESHOLDS[0]
                )
            else:
                result = detect_variance_shift(
                    observations, mean=0, sd=1, sd_ratio=3, threshold=THRESHOLDS[0]
                )
            for tally, alarm in zip(group, _alarms(result.log_scores, log_thresholds)):
                tally.observe(alarm, change)

    for (detector, scenario, change, effect), group in zip(scenarios, counts):
        for tally, threshold in zip(group, THRESHOLDS):
            eligible = trials - tally.before_change
            events = tally.false_alarms if change is None else len(tally.delays)
            yield (
                detector,
                scenario,
                effect,
                threshold,
                HORIZON,
                change,
                seed,
                trials,
                tally.before_change if change is not None else None,
                eligible,
                "false_alarm" if change is None else "post_change_detection",
                events,
                *_rate(events, eligible),
                median(tally.delays) if tally.delays else None,
            )


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--trials", type=_positive_int, default=TRIALS, help="streams per scenario"
    )
    parser.add_argument("--seed", type=int, default=SEED, help="pseudorandom seed")


def run(args: argparse.Namespace) -> None:
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "detector",
            "scenario",
            "actual_effect",
            "threshold",
            "horizon",
            "change",
            "seed",
            "trials",
            "prechange_alarms",
            "eligible",
            "event",
            "events",
            "event_pct",
            "event_ci_low_pct",
            "event_ci_high_pct",
            "median_detection_delay",
        ]
    )
    writer.writerows(_rows(args.trials, args.seed))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
