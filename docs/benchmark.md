# Synthetic benchmark

This check shows how a higher alarm threshold changes false alarms and detection delay under a known Gaussian baseline. It does not choose an operating threshold.

```sh
spc-detect benchmark > benchmark.csv
spc-detect benchmark --help
```

## Setup

The defaults use seed `20261216` and 2,000 independent streams of 120 observations per scenario. Each stream starts with independent `N(0, 1)` observations. For changed streams, the first post-change observation is 41. For each trial, the same Gaussian noise is used across scenarios, so differences are not driven by separate noise draws. Thresholds 50, 200, and 800 are evaluated on the same score trace.

| Detector | Model used by detector | Weaker simulated change | Matched simulated change |
| --- | --- | --- | --- |
| Mean | Mean moves by +2 baseline standard deviations | +1 | +2 |
| Variance | Standard deviation triples, mean unchanged | 1.5× standard deviation | 3× standard deviation |

The settings target increases only. The core also accepts mean decreases and smaller post-change standard deviations; those directions are tested against the likelihood definition but are not benchmarked here.

## Results

Each detection cell gives **detection by observation 120 / median delay**, among trials with no alarm before observation 41. Delay is counted only for detected trials and is zero for an alarm on observation 41. The baseline column counts any alarm by observation 120 in unchanged streams.

| Detector | Threshold | Baseline false alarm | Weaker detection / delay | Matched detection / delay |
| --- | ---: | ---: | ---: | ---: |
| Mean | 50 | 52.5% | 100% / 4 | 100% / 1 |
| Mean | 200 | 17.4% | 100% / 8 | 100% / 2 |
| Mean | 800 | 5.2% | 99.7% / 12 | 100% / 2 |
| Variance | 50 | 31.9% | 99.7% / 10 | 100% / 1 |
| Variance | 200 | 9.8% | 97.0% / 16 | 100% / 2 |
| Variance | 800 | 2.8% | 89.9% / 21 | 100% / 2 |

At threshold 800, the weaker variance change was detected in 1,784 of the 1,984 streams still eligible at the change. Of the original 2,000 streams, 16 triggered before the change and 200 never triggered. At lower thresholds there are more early alarms, even when the conditional detection column shows 100%. A value of 100% means every eligible simulated trial triggered by the horizon, not guaranteed detection. The eligible and detected groups can change with the threshold, so differences in median delay are descriptive; they are not paired estimates. Equal numeric thresholds do not give the two detectors the same false-alarm budget, so this is not a head-to-head comparison.

## Reading the CSV

- `actual_effect` is the simulated mean change in baseline standard deviations for `mean`, and the simulated standard-deviation ratio for `variance`. The detector's assumed effect stays fixed across scenarios.
- `trials` is the original number of streams. `prechange_alarms` counts alarms strictly before the change, and `eligible` excludes those streams. In baseline rows, `prechange_alarms` is blank and all streams are eligible.
- `events` counts false alarms in baseline rows or post-change detections in changed rows. `event_pct` divides by `eligible`. The two confidence columns are [95% Wilson intervals](https://itl.nist.gov/div898/handbook/prc/section2/prc241.htm) for individual simulated rates, not paired differences between rows or predictions for future data.
- `median_detection_delay` excludes missed and early alarms and is blank when no trial detects a change. A short median does not tell you how many trials missed the change.

These rates apply to the simulated 120-observation horizon, not average run length, continuous monitoring, or real data. They assume independent Gaussian observations and a known baseline. Choose a false-alarm budget and a monitoring horizon, then validate with separate simulations or relevant baseline data before adopting a threshold.
