# Hover validation (custom NumPy simulator)


## baseline_ideal

| Metric | Cascaded PID | Sliding Mode |
|---|---|---|
| Hover position RMSE (m) | 0.0000 | 0.0000 |
| Hover max position error (m) | 0.0001 | 0.0000 |
| Hover speed RMSE (m/s) | 0.0000 | 0.0000 |
| Hover max speed (m/s) | 0.0003 | 0.0001 |
| Hover max |roll| (deg) | 0.000 | 0.000 |
| Hover max |pitch| (deg) | 0.000 | 0.000 |
| Hover max |yaw error| (deg) | 0.000 | 0.000 |
| Mean T / (m g) | 1.0000 | 1.0000 |
| Max |T - m g| (N) | 0.001 | 0.000 |
| Mean rotor thrust / (m g / 4) | 1.0000 | 1.0000 |
| Rotor at a limit, hover (fraction) | 0.000 | 0.000 |
| Rotor at a limit, whole flight (fraction) | 0.000 | 0.000 |
| Take-off overshoot (m) | 0.0000 | 0.0000 |
| Take-off settling to 5 cm (s) | 2.04 | 2.04 |
| Vertical speed at 0.10 m (m/s) | -0.2590 | -0.2591 |
| Final height (m) | 0.000 | 0.000 |
| Final horizontal error (m) | 0.0000 | 0.0000 |

## ideal

| Metric | Cascaded PID | Sliding Mode |
|---|---|---|
| Hover position RMSE (m) | 0.0013 | 0.0000 |
| Hover max position error (m) | 0.0042 | 0.0001 |
| Hover speed RMSE (m/s) | 0.0014 | 0.0001 |
| Hover max speed (m/s) | 0.0054 | 0.0005 |
| Hover max |roll| (deg) | 0.000 | 0.000 |
| Hover max |pitch| (deg) | 0.000 | 0.000 |
| Hover max |yaw error| (deg) | 0.000 | 0.000 |
| Mean T / (m g) | 0.9999 | 1.0000 |
| Max |T - m g| (N) | 0.008 | 0.002 |
| Mean rotor thrust / (m g / 4) | 0.9999 | 1.0000 |
| Rotor at a limit, hover (fraction) | 0.000 | 0.000 |
| Rotor at a limit, whole flight (fraction) | 0.000 | 0.000 |
| Take-off overshoot (m) | 0.0000 | 0.0000 |
| Take-off settling to 5 cm (s) | 2.09 | 2.04 |
| Vertical speed at 0.10 m (m/s) | -0.2025 | -0.2105 |
| Final height (m) | 0.019 | 0.064 |
| Final horizontal error (m) | 0.0000 | 0.0000 |

## noisy

| Metric | Cascaded PID | Sliding Mode |
|---|---|---|
| Hover position RMSE (m) | 0.0035 | 0.0031 |
| Hover max position error (m) | 0.0062 | 0.0054 |
| Hover speed RMSE (m/s) | 0.0186 | 0.0156 |
| Hover max speed (m/s) | 0.0352 | 0.0274 |
| Hover max |roll| (deg) | 2.160 | 1.361 |
| Hover max |pitch| (deg) | 1.876 | 0.988 |
| Hover max |yaw error| (deg) | 0.099 | 0.068 |
| Mean T / (m g) | 1.0001 | 1.0002 |
| Max |T - m g| (N) | 0.796 | 0.928 |
| Mean rotor thrust / (m g / 4) | 1.0001 | 1.0002 |
| Rotor at a limit, hover (fraction) | 0.000 | 0.000 |
| Rotor at a limit, whole flight (fraction) | 0.000 | 0.000 |
| Take-off overshoot (m) | 0.0000 | 0.0011 |
| Take-off settling to 5 cm (s) | 2.10 | 2.04 |
| Vertical speed at 0.10 m (m/s) | -0.1854 | -0.1926 |
| Final height (m) | 0.018 | 0.064 |
| Final horizontal error (m) | 0.0021 | 0.0017 |

## force_1N

| Metric | Cascaded PID | Sliding Mode |
|---|---|---|
| Hover position RMSE (m) | 0.0035 | 0.0031 |
| Hover max position error (m) | 0.0062 | 0.0054 |
| Hover speed RMSE (m/s) | 0.0186 | 0.0156 |
| Hover max speed (m/s) | 0.0352 | 0.0274 |
| Hover max |roll| (deg) | 2.160 | 1.361 |
| Hover max |pitch| (deg) | 1.876 | 0.988 |
| Hover max |yaw error| (deg) | 0.099 | 0.068 |
| Mean T / (m g) | 1.0001 | 1.0002 |
| Max |T - m g| (N) | 0.796 | 0.928 |
| Mean rotor thrust / (m g / 4) | 1.0001 | 1.0002 |
| Rotor at a limit, hover (fraction) | 0.000 | 0.000 |
| Rotor at a limit, whole flight (fraction) | 0.000 | 0.000 |
| Max deviation after disturbance (m) | 0.0488 | 0.0576 |
| Settling time to 5 cm (s) | 0.00 | 0.14 |
| Settling time to 2 cm (s) | 0.31 | 0.32 |
| Take-off overshoot (m) | 0.0000 | 0.0011 |
| Take-off settling to 5 cm (s) | 2.10 | 2.04 |
| Vertical speed at 0.10 m (m/s) | -0.1854 | -0.1926 |
| Final height (m) | 0.018 | 0.064 |
| Final horizontal error (m) | 0.0021 | 0.0017 |

## force_3N

| Metric | Cascaded PID | Sliding Mode |
|---|---|---|
| Hover position RMSE (m) | 0.0035 | 0.0031 |
| Hover max position error (m) | 0.0062 | 0.0054 |
| Hover speed RMSE (m/s) | 0.0186 | 0.0156 |
| Hover max speed (m/s) | 0.0352 | 0.0274 |
| Hover max |roll| (deg) | 2.160 | 1.361 |
| Hover max |pitch| (deg) | 1.876 | 0.988 |
| Hover max |yaw error| (deg) | 0.099 | 0.068 |
| Mean T / (m g) | 1.0001 | 1.0002 |
| Max |T - m g| (N) | 0.796 | 0.928 |
| Mean rotor thrust / (m g / 4) | 1.0001 | 1.0002 |
| Rotor at a limit, hover (fraction) | 0.000 | 0.000 |
| Rotor at a limit, whole flight (fraction) | 0.000 | 0.000 |
| Max deviation after disturbance (m) | 0.1527 | 0.1799 |
| Settling time to 5 cm (s) | 0.36 | 0.36 |
| Settling time to 2 cm (s) | 2.56 | 1.09 |
| Take-off overshoot (m) | 0.0000 | 0.0011 |
| Take-off settling to 5 cm (s) | 2.10 | 2.04 |
| Vertical speed at 0.10 m (m/s) | -0.1854 | -0.1926 |
| Final height (m) | 0.018 | 0.064 |
| Final horizontal error (m) | 0.0021 | 0.0017 |

## torque

| Metric | Cascaded PID | Sliding Mode |
|---|---|---|
| Hover position RMSE (m) | 0.0035 | 0.0031 |
| Hover max position error (m) | 0.0062 | 0.0054 |
| Hover speed RMSE (m/s) | 0.0186 | 0.0156 |
| Hover max speed (m/s) | 0.0352 | 0.0274 |
| Hover max |roll| (deg) | 2.160 | 1.361 |
| Hover max |pitch| (deg) | 1.876 | 0.988 |
| Hover max |yaw error| (deg) | 0.099 | 0.068 |
| Mean T / (m g) | 1.0001 | 1.0002 |
| Max |T - m g| (N) | 0.796 | 0.928 |
| Mean rotor thrust / (m g / 4) | 1.0001 | 1.0002 |
| Rotor at a limit, hover (fraction) | 0.000 | 0.000 |
| Rotor at a limit, whole flight (fraction) | 0.000 | 0.000 |
| Max deviation after disturbance (m) | 0.0080 | 0.0089 |
| Settling time to 5 cm (s) | 0.00 | 0.00 |
| Settling time to 2 cm (s) | 0.00 | 0.00 |
| Take-off overshoot (m) | 0.0000 | 0.0011 |
| Take-off settling to 5 cm (s) | 2.10 | 2.04 |
| Vertical speed at 0.10 m (m/s) | -0.1854 | -0.1926 |
| Final height (m) | 0.018 | 0.064 |
| Final horizontal error (m) | 0.0021 | 0.0017 |
