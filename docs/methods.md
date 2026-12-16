# Methods and numeric limits

The two methods monitor independent scalar Gaussian observations against a specified alternative. The mean method assumes a known baseline standard deviation and one signed shift; the variance method assumes an unchanged known mean and one scale ratio. Both start a new scan for each batch, keep the first inclusive crossing and return the full log-score trace. Neither fits parameters, resets after an alarm, nor looks for both directions in one call.

Let `f` be the baseline density and `g` the specified post-change density. The [classical SR recurrence](https://arxiv.org/html/0904.3370v5) starts with `R_0 = 0` and updates `R_t = (1 + R_{t-1}) × g(x_t)/f(x_t)`. Equivalently, `R_t` is the sum over potential change positions of the products of likelihood ratios from that position to `t`.

For `z = (x - mean) / sd`, the two log likelihood ratios are:

| Alternative | `log(g(x)/f(x))` |
| --- | --- |
| Known mean shift, `d = shift / sd` | `d * (z - d/2)` |
| Known scale ratio, `r = sd_ratio`, unchanged mean | `-log(r) + (1 - 1/r²) * z²/2` |

The implementation runs the recurrence in log space to avoid overflow of the raw SR statistic. Tests calculate ordinary normal densities independently, enumerate every candidate change position, and compare the resulting scores and first alarm. They also cover equality at the threshold, an alarm on the final sample, no alarm, and invalid inputs.

## Numeric limits

The detector uses finite Python floating-point inputs, positive baseline `sd` and `threshold`, nonzero `shift`, and a positive `sd_ratio` different from one. It preserves the mean midpoint residual before scaling and uses exact arithmetic for selected extreme intermediate calculations. The returned log scores and threshold comparison still use floating-point rounding. If a calculation produces a nonfinite log score, the detector raises `ValueError` rather than reporting an alarm or no alarm for that batch. Near a threshold, do not assume exact real-number equality.

