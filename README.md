# spc-detection

Find the first alarm for a specified change in the mean or variance of Gaussian observations. Use the same two Shiryaev-Roberts detectors from Python or from a terminal. The baseline and the change you want to detect are inputs, not fitted by the package.

## Get started

Requires Python 3.10 or newer and has no runtime dependencies. Install from the root of this checkout:

```sh
python -m pip install .
spc-detect --help
spc-detect demo
```

## Scan a CSV

```sh
spc-detect detect mean examples/samples.csv --column value --baseline-mean 0 --baseline-sd 1 --shift 2 --threshold 200
spc-detect detect variance examples/variance.csv --column value --baseline-mean 0 --baseline-sd 1 --sd-ratio 2 --threshold 200
```

`mean` or `variance` selects the method, the CSV filename is positional, and `--column` names the column to read. The CSV must be UTF-8, have a header, and contain at least one observation. Use a decimal point for fractional values and put observations in the order to be tested. The number reported for an alarm is the **one-based position in the data**, excluding the header, not the value of the `sample` column or an estimate of when the change began. Missing, invalid or nonfinite values in the selected column cause an error; they are not skipped.

- `--baseline-mean` and `--baseline-sd` describe the known baseline distribution. `--shift` is a signed mean change in observation units. For variance, `--sd-ratio 2` means twice the baseline standard deviation, or four times the variance.
- `--threshold` is required; `200` is an example, not a default or recommendation. The threshold acts on the raw statistic; a trace shows its logarithm for numerical stability.
- `--json` prints the detector, number of observations and first alarm position (`null` if none). An alarm and no alarm both exit successfully; bad input returns a nonzero status. `--trace-out scores.csv` writes scores to a new file without overwriting an existing file.

The bundled CSVs are synthetic. The mean example increases the location from observation 6 and reports the first alarm at observation 7. The other example increases the spread from observation 6. Inspect command-specific flags with `spc-detect detect mean --help` or `spc-detect detect variance --help`.

## Automatic screening

```sh
spc-detect detect auto examples/auto.csv --column value --baseline-size 40 --seed 1
```

Use this optional mode when you can identify the first rows as a stable Gaussian baseline. The package estimates the baseline, screens mean and variance in both directions, and reports which scores crossed a jointly calibrated cutoff. Crossings are clues, not a diagnosis. The manual commands above still let you specify a model and threshold yourself. See the [assumptions, flags and independent null check](docs/automatic.md).

## Use from Python

```python
from spc_detection import detect_mean_shift

result = detect_mean_shift([0, 0.3, 2.5, 3], mean=0, sd=1, shift=2, threshold=10)
print(result.alarm)       # 1-based position or None
print(result.log_scores)  # one natural-log score per observation
```

`detect_variance_shift` takes `sd_ratio` instead of `shift`. `detect_auto(values, baseline_size=40)` runs the optional joint screen. See the [methods and numeric limits](docs/methods.md) for the formulas and assumptions.

## Reproduce the benchmark

```sh
spc-detect benchmark --trials 2000 --seed 20261216 > benchmark.csv
python -m unittest discover -s tests -v
```

The benchmark illustrates tradeoffs on synthetic data, not a calibrated threshold or evidence of real-data accuracy. See [setup, results and interpretation](docs/benchmark.md).

## About the research code

This package is based on [SPC](https://github.com/matanboaz/SPC). The original research scripts and their history belong to that separate repository and are not shipped or presented as supported methods here. The mean method in this package uses a specified shift, not the older prior-mixture model. See [code and data provenance](docs/provenance.md) for what this package implements and what is excluded.
