"""Command-line tools for Gaussian change detection."""

import argparse
import csv
import json
import sys
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import asdict
from math import isfinite, log
from pathlib import Path

from . import benchmark, demo
from .auto import DEFAULT_ALPHA, DEFAULT_TRIALS, detect_auto
from .detectors import detect_mean_shift, detect_variance_shift


def _values(path: Path, column: str) -> Iterator[float]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        try:
            header = next(reader, None)
            if not header:
                raise ValueError("CSV needs a header row")
            if header.count(column) != 1:
                if column in header:
                    raise ValueError(f"CSV column {column!r} is ambiguous")
                raise ValueError(f"CSV column {column!r} was not found")
            index = header.index(column)
            count = 0
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(
                        f"CSV line {reader.line_num}: wrong number of fields"
                    )
                try:
                    value = float(row[index])
                except ValueError:
                    value = float("nan")
                if not isfinite(value):
                    raise ValueError(
                        f"CSV line {reader.line_num}: {column!r} must be a finite number"
                    )
                count += 1
                yield value
            if not count:
                raise ValueError("CSV contains a header but no observations")
        except csv.Error as exc:
            raise ValueError(f"malformed CSV near line {reader.line_num}") from exc


def _detect(args: argparse.Namespace) -> None:
    samples = _values(args.input, args.column)
    settings = {
        "mean": args.baseline_mean,
        "sd": args.baseline_sd,
        "threshold": args.threshold,
    }
    with closing(samples):
        if args.detector == "mean":
            result = detect_mean_shift(samples, shift=args.shift, **settings)
        else:
            result = detect_variance_shift(samples, sd_ratio=args.sd_ratio, **settings)
    if args.trace_out is not None:
        # Exclusive create prevents clobbering the input or another existing file.
        with args.trace_out.open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(
                ["observation", "log_score", "log_threshold", "first_alarm"]
            )
            log_threshold = log(args.threshold)
            for t, score in enumerate(result.log_scores, 1):
                writer.writerow([t, score, log_threshold, int(result.alarm == t)])
    if args.json:
        payload = {
            "detector": args.detector,
            "observations": len(result.log_scores),
            "alarm": result.alarm,
        }
        print(json.dumps(payload, allow_nan=False))
    elif result.alarm is None:
        print(f"No alarm in {len(result.log_scores)} observations.")
    else:
        print(f"Alarm at observation {result.alarm} of {len(result.log_scores)}.")


def _auto(args: argparse.Namespace) -> None:
    with closing(_values(args.input, args.column)) as samples:
        result = detect_auto(
            samples,
            baseline_size=args.baseline_size,
            alpha=args.alpha,
            trials=args.trials,
            seed=args.seed,
        )
    if args.json:
        payload = asdict(result)
        payload["first_alarm"] = result.first_alarm
        print(json.dumps(payload, allow_nan=False))
        return
    print(
        f"Baseline: first {result.baseline_size} observations; monitored: {result.horizon}."
    )
    print(
        f"Joint false-alarm target: {result.alpha:g} (Gaussian model); trials: {result.trials}; seed: {result.seed}."
    )
    if result.first_alarm is None:
        print("No directional score crossed the joint cutoff.")
        return
    print(f"First crossing at observation {result.first_alarm}.")
    for direction, position in asdict(result.alarms).items():
        if position is not None:
            print(f"{direction.replace('_', ' ')} score: observation {position}.")
    print("A crossing is not a diagnosis of what changed.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spc-detect", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo_parser = commands.add_parser("demo", help="run the bundled synthetic example")
    demo.add_arguments(demo_parser)
    demo_parser.set_defaults(run=demo.run)
    benchmark_parser = commands.add_parser(
        "benchmark", help="write a synthetic benchmark as CSV"
    )
    benchmark.add_arguments(benchmark_parser)
    benchmark_parser.set_defaults(run=benchmark.run)
    detect_parser = commands.add_parser(
        "detect", help="scan an ordered numeric column in a CSV"
    )
    detectors = detect_parser.add_subparsers(dest="detector", required=True)
    for name, help_text in (
        ("mean", "specified Gaussian mean shift"),
        ("variance", "specified Gaussian scale change"),
    ):
        command = detectors.add_parser(name, help=help_text)
        command.add_argument(
            "input", type=Path, metavar="CSV", help="UTF-8 CSV with a header"
        )
        command.add_argument("--column", required=True, help="numeric column to scan")
        command.add_argument("--baseline-mean", required=True, type=float)
        command.add_argument(
            "--baseline-sd",
            required=True,
            type=float,
            help="positive baseline standard deviation",
        )
        if name == "mean":
            command.add_argument(
                "--shift",
                required=True,
                type=float,
                help="signed change in observation units",
            )
        else:
            command.add_argument(
                "--sd-ratio",
                required=True,
                type=float,
                help="post-change SD divided by baseline SD",
            )
        command.add_argument(
            "--threshold",
            required=True,
            type=float,
            help="positive threshold on the raw SR score",
        )
        command.add_argument(
            "--trace-out",
            type=Path,
            metavar="CSV",
            help="write log scores to a new CSV",
        )
        command.add_argument(
            "--json",
            action="store_true",
            help="print a JSON result (alarm is null when absent)",
        )
        command.set_defaults(run=_detect)
    automatic = detectors.add_parser(
        "auto", help="jointly screen for mean and variance changes"
    )
    automatic.add_argument(
        "input", type=Path, metavar="CSV", help="UTF-8 CSV with a header"
    )
    automatic.add_argument("--column", required=True, help="numeric column to scan")
    automatic.add_argument(
        "--baseline-size",
        required=True,
        type=int,
        help="number of leading, presumed-stable observations (at least 20)",
    )
    automatic.add_argument(
        "--alpha",
        default=DEFAULT_ALPHA,
        type=float,
        help="joint false-alarm target for the batch (default: 0.05)",
    )
    automatic.add_argument(
        "--trials",
        default=DEFAULT_TRIALS,
        type=int,
        help="number of independent simulated null streams (default: 999)",
    )
    automatic.add_argument(
        "--seed",
        type=int,
        help="reproduce calibration; otherwise generated and reported",
    )
    automatic.add_argument(
        "--json",
        action="store_true",
        help="print a JSON result with each direction's first crossing",
    )
    automatic.set_defaults(run=_auto)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as exc:
        print(f"spc-detect: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
