# Vision experiment 6 - end-to-end mission (NumPy simulator)

| Metric | static_clean | moving_line_noisy | moving_circle_noisy | moving_line_noisy_smc |
|---|---|---|---|---|
| Acquisition delay after take-off (s) | 0.20 | 0.44 | 0.44 | 0.44 |
| Static tracking: image RMSE (px) | 1.6 | 13.1 | 12.9 | 13.0 |
| Static tracking: world xy RMSE (m) | 0.011 | 0.167 | 0.165 | 0.166 |
| Moving tracking: image RMSE (px) | n/a | 9.4 | 10.4 | 9.4 |
| Moving tracking: world xy RMSE (m) | n/a | 0.117 | 0.130 | 0.117 |
| Moving tracking: world xy max (m) | n/a | 0.246 | 0.246 | 0.243 |
| Height RMSE while tracking (m) | 0.0076 | 0.0045 | 0.0042 | 0.0051 |
| Long target-loss events | 0 | 1 | 1 | 1 |
| Loss duration (s) | - | 3.56 | 3.56 | 3.56 |
| Modes during loss | - | COAST/HOVER/SEARCH | COAST/HOVER/SEARCH | COAST/HOVER/SEARCH |
| Max world xy error during loss (m) | - | 1.31 | 1.29 | 1.31 |
| Time to xy < 0.10 m after re-acquisition (s) | - | 3.01 | 2.94 | 3.22 |
| Short dropout runs (COAST only) | 2 | 46 | 46 | 45 |
| Detection rate, target visible | 1.00 | 0.80 | 0.80 | 0.80 |
| Landing: vz at 0.10 m (m/s) | -0.17 | -0.18 | -0.18 | -0.19 |
| Landing: final height (m) | 0.016 | 0.015 | 0.015 | 0.065 |
| Landing: final xy distance to target (m) | 0.013 | 0.075 | 0.074 | 0.075 |
| Rotor saturation fraction | 0.000 | 0.000 | 0.000 | 0.000 |
| Max tilt (deg) | 14.3 | 18.3 | 21.2 | 16.3 |

Landing is position-based over the vehicle's current horizontal position (not a visual landing). Static/moving tracking windows start 4 s after engagement or re-acquisition.
