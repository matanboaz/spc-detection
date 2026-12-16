"""Experimental vector-Gaussian SR score for one prespecified correlation change."""

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path
from secrets import randbits
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .detectors import _scan

Direction = Literal["increase", "decrease"]
Matrix = NDArray[np.float64]
_MAX_CONDITION = 1e8  # Numerical guard, not a minimum statistical sample size.
_MAX_WORK = 8_000_000


@dataclass(frozen=True)
class CorrelationResult:
    """Prototype score trace and first crossing, using the original row indices."""

    alarm: int | None
    log_scores: tuple[float, ...]
    log_cutoff: float
    baseline_size: int
    pair: tuple[int, int]
    baseline_correlation: float
    alternative_correlation: float
    alpha: float
    trials: int
    seed: int


@dataclass(frozen=True)
class _Model:
    mean: Matrix
    sd: Matrix
    correlation: Matrix
    alternative: Matrix
    baseline_cholesky: Matrix
    alternative_cholesky: Matrix


def _cholesky(matrix: Matrix, name: str) -> Matrix:
    try:
        factor = np.linalg.cholesky(matrix)
        if np.linalg.cond(matrix) > _MAX_CONDITION:
            raise ValueError(f"{name} correlation matrix is ill-conditioned")
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            f"{name} correlation matrix must be positive definite"
        ) from exc
    return factor


def _alternative(
    matrix: Matrix, pair: tuple[int, int], direction: Direction, fraction: float
) -> Matrix:
    """Change only one pair, in original standardized coordinates."""
    i, j = pair
    others = [k for k in range(len(matrix)) if k not in pair]
    bound = 1.0 if direction == "increase" else -1.0
    if others:
        # For a 2x2 residual block after conditioning on the other features,
        # positive determinant is equivalent to |rho - center| < radius.
        cross = matrix[np.ix_(others, [i, j])]
        explained = cross.T @ np.linalg.solve(matrix[np.ix_(others, others)], cross)
        remaining = 1 - np.diag(explained)
        if np.any(remaining <= 0):
            raise ValueError("pair has no numerically stable conditional variance")
        radius = float(np.sqrt(remaining.prod()))
        bound = float(explained[0, 1]) + bound * radius
    observed = float(matrix[i, j])
    target = observed + fraction * (bound - observed)
    if (direction == "increase" and target <= observed) or (
        direction == "decrease" and target >= observed
    ):
        raise ValueError(
            "pair change is too small to represent or outside its feasible interval"
        )
    candidate = matrix.copy()
    candidate[i, j] = candidate[j, i] = target
    return candidate


def _fit(
    prefix: Matrix, pair: tuple[int, int], direction: Direction, fraction: float
) -> _Model:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        center = prefix.mean(axis=0)
        scale = prefix.std(axis=0, ddof=1)
        standardized = (prefix - center) / scale
    if (
        not np.isfinite(standardized).all()
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError(
            "baseline columns must have finite, positive SD and representable standardization"
        )
    correlation = (standardized.T @ standardized) / (len(prefix) - 1)
    np.fill_diagonal(correlation, 1.0)
    baseline_cholesky = _cholesky(correlation, "baseline")
    alternative = _alternative(correlation, pair, direction, fraction)
    return _Model(
        center,
        scale,
        correlation,
        alternative,
        baseline_cholesky,
        _cholesky(alternative, "alternative"),
    )


def _trace(model: _Model, observations: Matrix) -> tuple[float, ...]:
    # The common original marginal scales cancel in the Gaussian density ratio.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        standardized = ((observations - model.mean) / model.sd).T
        baseline = np.linalg.solve(model.baseline_cholesky, standardized)
        alternative = np.linalg.solve(model.alternative_cholesky, standardized)
        determinant_term = (
            np.log(np.diag(model.baseline_cholesky)).sum()
            - np.log(np.diag(model.alternative_cholesky)).sum()
        )
        log_lrs = determinant_term + 0.5 * (
            (baseline**2).sum(axis=0) - (alternative**2).sum(axis=0)
        )
    # Reuse the validated scalar SR recursion on the vector log likelihoods.
    # Its internal alarm at 1 is ignored in favor of the calibrated log cutoff.
    return _scan(log_lrs, 1, float).log_scores


def detect_correlation(
    rows: ArrayLike,
    *,
    baseline_size: int,
    pair: tuple[int, int],
    direction: Direction,
    fraction: float = 0.5,
    alpha: float = 0.05,
    trials: int = 399,
    seed: int | None = None,
) -> CorrelationResult:
    """Screen one declared pair/direction with approximate parametric calibration.

    Each row is a vector; pair indices are zero-based. First alarm is one-based
    in the entire data, or None. This score cannot uniquely diagnose correlation
    and is not calibrated for unannounced pair/direction or repeated scans.
    """
    if np.iscomplexobj(rows):
        raise ValueError("expected real numeric observations")
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or data.shape[1] < 2 or not np.isfinite(data).all():
        raise ValueError(
            "expected a finite rectangular array with at least two columns"
        )
    count, dimension = data.shape
    if (
        not isinstance(baseline_size, int)
        or isinstance(baseline_size, bool)
        or not dimension < baseline_size < count
    ):
        raise ValueError(
            "baseline_size must exceed the column count and leave monitoring rows"
        )
    if (
        len(pair) != 2
        or pair[0] == pair[1]
        or not all(
            isinstance(i, int) and not isinstance(i, bool) and 0 <= i < dimension
            for i in pair
        )
    ):
        raise ValueError("pair must have two distinct, valid column indices")
    if direction not in ("increase", "decrease"):
        raise ValueError("direction must be increase or decrease")
    if not isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1, exclusive")
    if not isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1, exclusive")
    if (
        not isinstance(trials, int)
        or isinstance(trials, bool)
        or not 19 <= trials <= 19_999
    ):
        raise ValueError("trials must be an integer from 19 to 19999")
    if trials * count * dimension**2 > _MAX_WORK:
        raise ValueError("calibration is too large; reduce trials, rows, or columns")
    tail_ranks = int(Fraction(str(alpha)) * (trials + 1))
    if not tail_ranks:
        raise ValueError("too few trials for this alpha; need trials + 1 >= 1/alpha")
    if seed is not None and (
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer or None")
    model = _fit(data[:baseline_size], pair, direction, fraction)
    trace = _trace(model, data[baseline_size:])
    if seed is None:
        seed = randbits(64)
    rng = np.random.default_rng(seed)
    maxima = []
    for _ in range(trials):
        simulated = rng.standard_normal(data.shape) @ model.baseline_cholesky.T
        try:
            fitted = _fit(simulated[:baseline_size], pair, direction, fraction)
            maxima.append(max(_trace(fitted, simulated[baseline_size:])))
        except ValueError as exc:
            raise ValueError(
                "calibration encountered an unstable synthetic baseline; choose a longer or better-conditioned baseline"
            ) from exc
    cutoff = sorted(maxima)[-tail_ranks]
    alarm = next(
        (i for i, score in enumerate(trace, baseline_size + 1) if score > cutoff), None
    )
    i, j = pair
    return CorrelationResult(
        alarm,
        trace,
        cutoff,
        baseline_size,
        pair,
        float(model.correlation[i, j]),
        float(model.alternative[i, j]),
        alpha,
        trials,
        seed,
    )


def _read_rows(path: Path, columns: list[str]) -> list[list[float]]:
    if len(set(columns)) != len(columns):
        raise ValueError("select distinct columns")
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = next(reader, [])
        if any(header.count(column) != 1 for column in columns):
            raise ValueError(
                "each selected column must occur exactly once in the CSV header"
            )
        indices = [header.index(column) for column in columns]
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"CSV line {reader.line_num}: wrong number of fields")
            try:
                values = [float(row[i]) for i in indices]
            except ValueError as exc:
                raise ValueError(
                    f"CSV line {reader.line_num}: selected columns must be finite numbers"
                ) from exc
            if not all(map(isfinite, values)):
                raise ValueError(
                    f"CSV line {reader.line_num}: selected columns must be finite numbers"
                )
            rows.append(values)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "--columns", nargs="+", required=True, help="CSV columns in modeled vector"
    )
    parser.add_argument(
        "--pair", nargs=2, required=True, help="two names from --columns"
    )
    parser.add_argument("--baseline-size", type=int, required=True)
    parser.add_argument("--direction", choices=("increase", "decrease"), required=True)
    parser.add_argument(
        "--fraction",
        default=0.5,
        type=float,
        help="fraction toward feasible correlation limit",
    )
    parser.add_argument("--alpha", default=0.05, type=float)
    parser.add_argument("--trials", default=399, type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        result = detect_correlation(
            _read_rows(args.input, args.columns),
            baseline_size=args.baseline_size,
            pair=(args.columns.index(args.pair[0]), args.columns.index(args.pair[1])),
            direction=args.direction,
            fraction=args.fraction,
            alpha=args.alpha,
            trials=args.trials,
            seed=args.seed,
        )
    except (OSError, ValueError, csv.Error) as exc:
        print(f"spc-correlation: {exc}", file=sys.stderr)
        return 2
    payload = asdict(result)
    del payload["log_scores"]
    payload["pair"] = args.pair
    payload["direction"] = args.direction
    payload["status"] = "experimental score; not a diagnosis of a correlation change"
    print(json.dumps(payload, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
