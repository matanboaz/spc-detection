# Automatic screening of one series

```sh
spc-detect detect auto examples/auto.csv --column value --baseline-size 40 --seed 1
```

Choose the baseline before checking the results. `--baseline-size 40` says the first 40 measurements are already believed to be stable and representative. They are used to estimate the mean and sample standard deviation. They are never scanned for alarms. All remaining rows form one fixed monitoring horizon, and the output uses one-based positions in the original data, excluding the CSV header.

By default auto mode uses a 5% joint false-alarm target (`--alpha 0.05`) and 999 simulated null streams (`--trials 999`). With no `--seed`, it generates and reports one; supply it to replay the calibration. `--json` reports the baseline estimates, horizon, cutoff, seed and first crossing for each direction.

## What the result means

Auto mode tries four specified alternatives in standardized units: mean shifts of +1 and −1 baseline SD, and post-change SD ratios of 1.5 and 1/1.5. It reports each score that crosses, and the earliest such observation. It does not estimate the size or time of a change, or decide which explanation is true. For example, a shift in mean can also increase squared deviations from the old mean and trigger the variance-increase score. In the included CSV, the only simulated change is a mean increase at observation 56; both scores first cross at 59 with the settings above.

This is a fixed-horizon batch screen, not a live monitor. The null model is independent, identically normally distributed observations across both the stable baseline and monitoring period. The simulation does not verify that the baseline is stable, protect against autocorrelation, or guarantee an alarm on weak changes. The mode accepts one column. It does not detect relationships between columns.

The baseline must contain at least 20 observations with positive finite sample standard deviation, and at least one observation must follow it. Nonfinite inputs, nonrepresentable standardized values and overly large calibration requests are rejected. `trials` must be 19–19,999, and `trials + 1` must be at least `1/alpha` for a nonempty rejection tail. The size check uses `trials * (baseline_size + 4 * horizon) <= 5,000,000` to bound local computation.

## Joint calibration

For each simulated unchanged `N(0, 1)` series, fit the baseline again and compute the largest log score across all four directions and all monitoring times. The same fitting rule and scoring are applied to the real series. Under the independent Gaussian null, the distribution of this standardized statistic does not depend on the unknown true mean or SD, so the observed-stream maximum and independently simulated null maxima are exchangeable in the ideal model.

With `B` simulations, let `k = floor(alpha * (B + 1))`. Use the `k`th largest simulated maximum as the cutoff. Require a score *strictly above* it, so ties cannot add false crossings. With no ties, an exchangeable observed maximum is in the largest `k` of the `B + 1` values with probability `k/(B + 1)`. This is a single test for any crossing, not a separate 5% test for each direction. It is a model-based target averaged over independent datasets and fresh calibration draws, not a guarantee for a fixed calibration seed or a specific realized baseline. Set the baseline, horizon and settings before inspecting results. Changing settings or rerunning repeatedly to look for a crossing is not covered by this calibration.

## Reproduce the null check

From a source checkout, run `python -m checks.validate_auto`. It uses separate Gaussian streams and an independent implementation using ordinary Gaussian densities and raw scores. For a 40-point baseline and 50 monitored observations at a 5% target, seed 1 gave 411 false crossings among 10,000 unchanged streams (4.11%; Wilson 95% interval 3.74%–4.52%). Calibration seeds 2–5 gave 4.88%, 4.17%, 5.74%, and 4.33% on the same check streams. The variation illustrates why a specific fitted cutoff need not have exactly the target rate. These are synthetic checks, not a guarantee for real data.
