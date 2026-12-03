# TECHNICAL REPORT
## Hoverwise: a 6-DOF Quadcopter for Aerial Surveillance, with Hover Validation and Vision-Based (IBVS) Flight

**Course:** Robot Modeling and Control · **Group 1:** Charitha Sri, Rishika, Shreedhanvi, Maanya Sri

> Every equation is stated once, with one set of symbols, in [`HOVERWISE_MATHEMATICAL_MODEL.pdf`](HOVERWISE_MATHEMATICAL_MODEL.pdf)
> (LaTeX source next to it). This report summarises the model, ties each part to its source file and test, and reports measured
> results. Every number comes from a result file in `results/`, named in the text. Module names in the PDF's "Code:" lines are the
> original flat file names; the README maps them to the `hoverwise` package.

---

## 1. Executive summary

Hoverwise is a simulation-only 6-DOF quadcopter for aerial surveillance. The project implements, from first principles in
NumPy: forward and velocity kinematics, a 12-state nonlinear rigid-body model integrated with RK4, differential-flatness
reference generation, constrained rotor allocation, 3-D A\*/RRT\* planning, minimum-snap/-jerk trajectories, cascaded PID and
sliding-mode (SMC) flight controllers, a synthetic downward camera with an OpenCV colour detector, and an image-based visual
servoing (IBVS) controller that feeds the same flight controllers.

Beyond the core modelling and control work, the project includes:

1. **One consistent mathematical model** (Sec. 4–17), checked against the code; the differential-flatness attitude uses the same
   construction as the controllers (Sec. 10).
2. **Hover validation** (Sec. 18): take-off, hover, disturbance, recovery and landing, with metrics and automated tests; the
   ideal-hover equilibrium is checked exactly.
3. **An end-to-end vision-based mission** (Sec. 19): take-off → acquire → IBVS tracking of a moving target with image noise, dropped
   detections and latency → target loss (COAST → HOVER → SEARCH) → re-acquisition → landing. The position-based baseline (PBVS) is
   kept for comparison.
4. **An IBVS vs PBVS demo UI** (Sec. 23) whose every number comes from the simulator.

Headline measured results (all NumPy simulator, seeded, files named in the sections):

| Item | Result |
|---|---|
| Ideal hover, baseline model (no ground effect/lag/gyro) | exact equilibrium: position RMSE ≈ 0, T/(mg) = 1.0000, rotor thrust = mg/4 (PID and SMC) |
| Noisy hover (sensor noise on), 6 s window | position RMSE 3.5 mm (PID) / 3.1 mm (SMC); max roll 2.2° / 1.4°; no rotor at a limit |
| 1 N, 0.5 s force pulse in hover | max deviation 4.9 cm (PID) / 5.8 cm (SMC); back within 2 cm after 0.31 s / 0.32 s |
| Vision mission, moving target, noisy images + 10 % dropout + 1-frame latency + 3.5 s occlusion | acquired 0.44 s after take-off; world horizontal RMSE 0.117 m (moving target, steady windows); occlusion triggers COAST, HOVER and SEARCH; target re-acquired; landing final height 1.5 cm |
| Test suite | 227 tests, see Sec. 24 |

What this does **not** show: no hardware flight, no real camera images, the MuJoCo demo figures are stored results, and no claim of
global or asymptotic stability (Sec. 15).

---

## 2. Scope and what is real, simulated or only documented

| Component | Status |
|---|---|
| NumPy 12-state simulator, RK4, motor lag, ground effect, rotor gyro, drag, disturbances | implemented, tested, used by every result except the MuJoCo demo |
| Constrained rotor allocation (81 active sets) | implemented, tested |
| Cascaded PID and SMC | implemented, tuned, tested |
| A\*, RRT\*, min-snap/min-jerk, planning pipeline | implemented, tested |
| Synthetic camera (homography-warped textured ground + coloured target), OpenCV HSV detector | implemented, tested; images rendered from the **true** pose |
| IBVS (reduced 4-DOF virtual-camera law) closed in the loop | implemented, tested, experiments in `results/vision/` |
| Hover validation | implemented, tested |
| End-to-end vision mission | implemented, tested |
| IBVS vs PBVS demo UI (Flask) | implemented, tested |
| MuJoCo model and bridge, MuJoCo flight demo | provided; model and bridge tested with MuJoCo installed; demo figures are the stored results of `run_demo.py` |
| MuJoCo demo gimbal tracking | **scripted** gimbal servo tracking; it is **not** IBVS |
| `hoverwise/mujoco_env/mujoco_standin.py` | rigid-body stand-in used to exercise the bridge when MuJoCo is absent; it is **not** MuJoCo |
| Blade flapping, wake interaction, contact dynamics, state estimator, real sensor models | **not** modelled |
| Hardware | none |

---

## 3. System architecture

```mermaid
flowchart LR
  subgraph Plan[Offline planning]
    A[A* / RRT*] --> T[Min-snap / min-jerk trajectory]
  end
  subgraph Vis[Vision layer 25 Hz]
    CAM[Synthetic camera<br/>rendered from TRUE pose] --> DET[OpenCV HSV detector]
    DET --> FE[Features s = x_v y_v Z alpha<br/>de-rotated by MEASURED roll/pitch]
    FE --> IB[IBVS law<br/>u_c = -L^-1 (Λe + Λi∫e)]
    IB --> SG[Setpoint generator<br/>tau_v, a_max, leash]
  end
  T -->|position mode: p_d v_d a_d psi_d| CTRL
  SG -->|vision mode: p_d v_d a_d psi_d| CTRL
  subgraph Fl[Flight loop 100 Hz]
    CTRL[Cascaded PID / SMC<br/>flatness tilt + computed torque] --> ALLOC[Constrained rotor allocation]
    ALLOC --> PLANT[12-state plant, RK4<br/>lag, ground effect, gyro, drag]
    PLANT -->|true state| NOISE[Sensor noise]
    NOISE -->|measured state| CTRL
    NOISE -->|measured roll pitch yaw z| FE
    PLANT -->|true pose| CAM
  end
```

The flight controller never knows whether its set-points come from a trajectory or from IBVS. In the vision mission the mode switches
between the two sources (Sec. 19).

---

## 4. Frames, conventions and notation
World frame {I}: x forward, y **left**, z **up**, gravity −g e₃ (right-handed). Body {B}: x forward, y left, z up (along rotor thrust).
Camera {C} (OpenCV): x right, y down, z optical axis; the onboard camera looks straight down with x_C = −y_B, y_C = −x_B, z_C = −z_B and
is mounted at r_bc = (0, 0, −0.05) m. Attitude is Z-Y-X Euler η = (φ, θ, ψ), R = R_z(ψ)R_y(θ)R_x(φ).
State **x = [ξ, v, η, ω]** (12 states): ξ = (x, y, z) position, v world velocity, ω = (ω_x, ω_y, ω_z) body angular velocity. (The earlier
documents used *p* for position and *p, q, r* for body rates; position is now ξ to avoid the clash. Code arrays are unchanged:
`x[0:3], x[3:6], x[6:9], x[9:12]`.) Virtual input **u = [T, τ_φ, τ_θ, τ_ψ]**; rotor thrust f_i = k_t Ω_i².
Rotors (X configuration, arm d = 0.225 m, positions (±d/√2, ±d/√2)): R1 front-right (σ=+1), R2 rear-right (−1), R3 rear-left (+1),
R4 front-left (−1); σ = +1 means counter-clockwise seen from above. Parameters: m = 1.05 kg, I = diag(8.1·10⁻³, 8.1·10⁻³, 1.42·10⁻²) kg m²,
k_t = 2.98·10⁻⁵ N/(rad/s)², k_d = 1.14·10⁻⁶ N m/(rad/s)², f ∈ [0.298, 12] N (Ω ∈ [100, 634.5] rad/s, thrust-to-weight 4.66), τ_m = 0.02 s, Δt = 0.01 s.
The gimbal camera of the MuJoCo demo has its own frames; they are described in `docs/quadcopter_gimballed_camera_mathematical_model.tex`.

## 5. Forward kinematics
p_ri = ξ + R r_i^B for rotor i; q^I = R q^B + ξ; T ∈ SE(3). `hoverwise/kinematics.py`; tests in `tests/test_kinematics_math.py`.

## 6. Velocity kinematics and Jacobians
ω = W(η) η̇, det W = cos θ, singular at θ = ±90°; Yoshikawa measure |cos θ|. The controllers limit tilt to **30°**, so cos θ ≥ 0.866
for the reference (the earlier text said 35°/0.819; that was wrong for the code). Body-twist Jacobian J = blkdiag(R, W⁻¹).
`attitude_jacobian_w_inv` clamps |cos θ| ≥ 10⁻⁴ instead of failing (documented behaviour; the model is meaningless beyond ≈ 80° pitch).
Tests check Ṙ ↔ W η̇ by finite differences, W W⁻¹ = I, det W, J.

## 7. Underactuation
6 degrees of freedom, 4 inputs; translation is obtained by tilting the thrust vector, hence the cascade position → tilt → torque and
the flatness-based reference (outputs x, y, z, ψ).

## 8. Dynamics (baseline and extensions)
Baseline: ξ̇ = v; m v̇ = R [0 0 T]ᵀ − m g e₃ − D_v (v − v_w) + F_d; η̇ = W⁻¹ω; I ω̇ = τ − ω × Iω − D_ω ω + τ_d, with
D_v = diag(0.15, 0.15, 0.25) N/(m/s) in the world frame and D_ω = diag(0.012, 0.012, 0.018) N m/(rad/s).
Extensions, each implemented and switchable: ground effect (Cheeseman factor clipped to [1, 1.35] for z < 0.6 m, 1.3 below 5 cm), motor lag
(first-order lag on rotor speed), rotor gyroscopic torque I_r(ω × e₃)Σσ_iΩ_i, and a kinematic ground clamp (z ≥ 0; **not** a contact model).
Hover equilibrium (checked exactly in `tests/test_hover.py`): T = mg, τ = 0, f_i = mg/4 = 2.575 N, Ω_i = 294.9 rad/s, ẋ = 0.

## 9. Numerical integration
RK4 at 0.01 s. The motor lag is a **discrete** update applied once per step; the achieved wrench B Ω² is **held over the four RK4 stages**; wind, force
and torque disturbances are sampled at the start of the step and held. So the integrator is fourth order for the rigid-body part and
zero-order-hold for actuator and disturbance inputs.

## 10. Differential flatness and desired attitude
F = m(a_d + g e₃) + D_v v_d, T = ‖F‖; with f′ = R_z(ψ_d)ᵀF: **θ_d = atan2(f′₁, f′₃), φ_d = atan2(−f′₂, √(f′₁² + f′₃²))**, R_d = R(φ_d, θ_d, ψ_d).
Then R_d e₃ = F/‖F‖ and the yaw of R_d is exactly ψ_d. Sign checks (tested): +x acceleration → θ > 0; +y acceleration → φ < 0; at ψ = 90° a +x acceleration → φ > 0.
**Audit finding fixed:** `kinematics.flatness_inverse_kinematics` built R_d with a ZXY-style cross-product construction but extracted Z-Y-X Euler angles, which
gave a yaw ≠ ψ_d and tilt angles differing from the controllers' by up to 0.22 rad, and it used an arbitrary isotropic drag default. It now shares
`kinematics.tilt_from_force` with the controllers (`controllers._tilt_from_force` delegates to it). The function was previously unused and untested
(the controllers never called it), so no earlier flight result changes; tests: `test_flatness_*`.

## 11. Rotor allocation
[T, τ_φ, τ_θ, τ_ψ]ᵀ = M f with rows (1,1,1,1), (y_i), (−x_i), (−σ_i k), k = k_d/k_t = 0.038 m. Explicitly the roll row is (−a, −a, a, a), the pitch row
(−a, a, a, −a), the yaw row (−k, k, −k, k), a = d/√2 = 0.159 m. (A docstring in `kinematics.control_allocation_matrix` had the pitch-row signs the wrong way round;
the matrix itself was right and the docstring is corrected.) The controllers use constrained, priority-weighted least squares
min‖S(Mf − u)‖² s.t. f_min ≤ f_i ≤ f_max (roll/pitch > thrust > yaw), solved exactly over the 3⁴ = 81 active sets, and send the plant the **achieved**
wrench M f. The MJCF actuator geometry gives the same M (tested without MuJoCo).

## 12. Path planning
A\*: 26-connected voxel lattice, Euclidean edge cost and heuristic (admissible, consistent), inflated obstacles with exact signed-distance checks, line-of-sight
shortcut, explicit `no_path` status. RRT\*: goal bias 0.15, step 1.2 m, choose-parent, rewiring with cost propagation, radius min(γ(ln n/n)^{1/3}, 1.2 m), γ = 1.1γ\*; asymptotic
optimality only as n → ∞ (with the budgets used the radius sits at its cap), `partial` status if the goal is not reached. `hoverwise/planning/path_planning.py`.

## 13. Trajectory generation
Per axis, minimum snap (degree 7, C⁶, rest at both ends) or minimum jerk (degree 5, C⁴) by a square linear system in normalised segment time; segment times
max(d/v_avg, 1 s), uniformly scaled until tilt/thrust/acceleration limits hold; the pipeline adds waypoints until the sampled clearance meets the requirement. `hoverwise/planning/trajectory.py`, `hoverwise/planning/pipeline.py`.

## 14. Feedback control
Position loop (PID or SMC with tanh boundary layer, position-error clamp 5 m/s xy, 2.5 m/s z), force F = m a_c + m g e₃ + D_v v scaled to a 30° tilt, T = F·R e₃,
desired attitude from Sec. 10 with the **measured** yaw, desired Euler rates from the reference jerk and yaw rate; attitude loop with exact computed-torque inversion
τ = I(W η̈_c + Ẇ η̇) + ω × Iω + D_ω ω, torque limits (1, 1, 0.3) N m, anti-windup; then constrained allocation. Tuned gains in `results/tuning/`
(PID ω_n,pos = 3.2 rad/s, ζ = 0.9, ω_n,att = 14 rad/s, ζ_att = 0.7; SMC Λ_p = 4, k_p = 2, K_p = 2, ε_p = 1, Λ_η = 12, k_η = 8, K_η = 15, ε_η = 2). `hoverwise/control/controllers.py`; derivations in `docs/FEEDBACK_CONTROL_GUIDE.md`.

## 15. Stability analysis — what is and is not claimed
*Argued:* with an exact inertia model and unsaturated torque the computed-torque law gives linear error dynamics ë_η = −K_d ė_η − K_p e_η (K_i = 0), exponentially stable for positive gains; the cascade
is designed with attitude bandwidth (14 rad/s) more than four times the position bandwidth (3.2 rad/s), a time-scale-separation **heuristic**. For each SMC loop, V = ½s² gives V̇ ≤ −k s² − (K tanh 1 − D̄)|s| outside the
boundary layer if |d| ≤ D̄ < 0.76K, assuming exact nominal inversion, no saturation and an instantaneous inner loop. A constant disturbance leaves a residual (no integrator) that matches the boundary-layer prediction (Exp 2, 8).
*Not claimed:* **global or asymptotic stability of the full nonlinear, saturated, cascaded closed loop** (rotation group, Euler singularity, rotor/torque/tilt saturation, lag, ground effect, noise, and in the vision case a delayed and intermittent
image measurement). No Lyapunov function for that system is given. The support for the controllers is empirical (Sec. 18–21 and `tests/test_stress.py`).

## 16. Camera model and IBVS
Camera 320 × 240, 80° horizontal FoV (f = 190.7 px, principal point (160, 120)). Target: red disk r = 0.30 m with a blue marker 0.45 m ahead. Features s = (x_v, y_v, Ẑ, α) of a **virtual level, yaw-following camera**
R_wv = R_z(ψ)R_bc obtained by de-rotating the normalised pixel by the **measured** roll and pitch; Ẑ = r√(π/a_v) from the (de-rotated) disk area (0.85 px blob-edge calibration), α from red to blue. Desired s\* = (0, 0, 2.5 m, −π/2).
The reduced 4 × 4 interaction matrix for u_c = (v_x, v_y, v_z, w_z) is L_v = [[−1/Z, 0, x/Z, y], [0, −1/Z, y/Z, −x], [0, 0, −1, 0], [0, 0, 0, −1]] (det = 1/Z², tested by finite differences), and the law is
**u_c = −L̂_v⁻¹ (Λ e + Λ_i ∫e dt)**, Λ = diag(1.3, 1.3, 1.2, 0.8), Λ_i = diag(0.6, 0.6, 0, 0.6), with an integral zone, clamp and saturation anti-windup. **It is not a generic 6-DOF camera controller**: roll and pitch are not commanded.
Velocity limits 1.5 m/s (xy), 0.8 m/s (z), 0.8 rad/s. Target loss: TRACKING → COAST (≤ 0.5 s, command decays, τ = 0.3 s) → HOVER (≤ 2 s) → SEARCH (climb 0.3 m/s to 6 m). `hoverwise/vision/ibvs.py`, `hoverwise/vision/`.

## 17. Vision-to-flight loop
Plant and controller 100 Hz; sensor noise on the state the controller sees (σ_ξ 1 cm, σ_v 2 cm/s, σ_η 0.3°, σ_ω 0.01 rad/s); camera, detector and IBVS 25 Hz; optional 1-frame (40 ms) latency; images rendered from the **true** pose, features
de-rotated with the **measured** roll/pitch (as with an IMU); IBVS output → setpoint generator (first-order velocity filter τ_v = 0.15 s, a_max 1.5 m/s² xy / 1.0 z, leash 0.6 m, yaw leash 0.5 rad) → the same flight controllers. The target position is never given to the vehicle. Image-space errors (pixels, features) and
world-space errors (against ground truth) are recorded separately.

---

## 18. Hover validation — `hoverwise/simulation/hover.py`, `experiments/run_hover_validation.py`, `tests/test_hover.py`, `results/hover/`
Sequence: rest on the ground → minimum-snap take-off to (0, 0, 2 m) (0.8 m/s) → hover → pulse disturbance at t = 8.5 s → recovery → landing at 0.35 m/s → 2 s on the ground. The ideal equilibrium is compared against the measured hover on the **true** state.
Six cases, same seed and noise sequence for PID and SMC (σ as in Sec. 17): `baseline_ideal` (baseline model only), `ideal`, `noisy`, `force_1N`, `force_3N` (0.5 s world +x pulses), `torque` (0.02, −0.02, 0.01) N m for 0.3 s. A scripted reference is **not** presented as vision-based hovering.

| Metric (hover window 3.5–8.5 s) | baseline model | full model, noise-free (PID / SMC) | noisy (PID / SMC) |
|---|---|---|---|
| position RMSE (m) | 0.0000 | 0.0013 / 0.0000 | 0.0035 / 0.0031 |
| max |roll|, |pitch| (deg) | 0 | 0 / 0 | 2.16, 1.88 / 1.36, 0.99 |
| mean T/(mg) | 1.0000 | 0.9999 / 1.0000 | 1.0001 / 1.0002 |
| mean rotor thrust / (mg/4) | 1.0000 | 0.9999 / 1.0000 | 1.0001 / 1.0002 |
| max \|T − mg\| (N) | 0.001 | 0.008 / 0.002 | 0.80 / 0.93 |
| rotors at a limit (fraction of hover) | 0 | 0 | 0 |

| Disturbance (noisy) | max deviation (PID / SMC) | settle to 2 cm after the pulse | max tilt |
|---|---|---|---|
| 1 N force, 0.5 s | 0.049 / 0.058 m | 0.31 / 0.32 s | 9.2° / 9.4° |
| 3 N force, 0.5 s | 0.153 / 0.180 m | 2.56 / 1.09 s | ≈ 25–26° |
| torque pulse | 8–9 mm | already within 2 cm (0 s) | 1.9° / 1.3° |

Actuators: rotor thrust 1.66–3.60 N over the noisy flight, limits 0.298–12 N, **no rotor at a limit** in the hover cases. Landing: speed at 0.10 m height ≈ −0.19 / −0.20 m/s, max descent 0.77 m/s, final height 1.8 cm (PID) / 6.4 cm (SMC) — the controllers have
**no touchdown logic** and the ground effect leaves the vehicle floating a few centimetres; the SMC has no integrator. Files: `results/hover/hover_metrics.json|md`, `timeseries_*.csv`, `hover_ideal.png`, `hover_force_1N.png`, `hover_force_3N.png`.

## 19. End-to-end vision-based mission — `hoverwise/vision/mission.py`, `experiments/vision/run_vision_exp6_mission.py`, `tests/test_vision_mission.py`, `results/vision/exp6_mission/`
Phases: **TAKEOFF** (position-based min-snap climb from the pad (−1.6, −1.2) to 4 m) → **ACQUIRE** (hold; engage on 5 consecutive detections) → **VISION** (IBVS drives motion; modes TRACKING/COAST/HOVER/SEARCH) → **LAND** (position-based
descent over the current horizontal position, at 0.35 m/s). **The landing is not visual.** The target stays still, moves 0.4 m/s on a line or circle from t = 10 s to 26 s and stops; landing begins at t = 30 s (16 s for the static scenario) if IBVS is TRACKING.
Noisy scenarios: pixel noise 4 grey levels, 10 % dropped detections, 1 frame latency, occlusion 14.0–17.5 s (longer than t_search = 2 s so that SEARCH occurs), seed 1.

| Scenario (seed 1) | static_clean | moving_line_noisy | moving_circle_noisy | moving_line_noisy_smc |
|---|---|---|---|---|
| acquisition delay after take-off (s) | 0.20 | 0.44 | 0.44 | 0.44 |
| moving target: image RMSE, de-rotated (px) | n/a | 9.4 | 10.4 | 9.4 |
| moving target: world horizontal RMSE / max (m) | n/a | 0.117 / 0.246 | 0.130 / 0.246 | 0.117 / 0.243 |
| height RMSE while tracking (m) | 0.0076 | 0.0045 | 0.0042 | 0.0051 |
| static target: image RMSE (px) / world horizontal RMSE (m) | 1.6 / 0.011 | 13.1 / 0.167 | 12.9 / 0.165 | 13.0 / 0.166 |
| long target-loss events (modes) | 0 | 1 (COAST/HOVER/SEARCH, 3.56 s) | 1 (same) | 1 (same) |
| max world xy error during the loss (m) | — | 1.31 | 1.29 | 1.31 |
| time to < 0.10 m after re-acquisition (s) | — | 3.01 | 2.94 | 3.22 |
| detection rate when target visible | 1.00 | 0.80 | 0.80 | 0.80 |
| landing: v_z at 0.10 m (m/s) / final height (m) | −0.17 / 0.016 | −0.18 / 0.015 | −0.18 / 0.015 | −0.19 / 0.065 |
| final xy distance to target (m) | 0.013 | 0.075 | 0.074 | 0.075 |
| rotor saturation fraction / max tilt | 0 / 14.3° | 0 / 18.3° | 0 / 21.2° | 0 / 16.3° |

Reading the table honestly: the tracking windows begin 4 s after engagement or re-acquisition; the 12–17 cm world error of the noisy runs includes frequent dropped detections (about 46 short COAST runs) and the one-frame latency, and
is larger than the noise-free value (1 cm). Image-space and world-space errors are different quantities (px of the de-rotated image vs metres against ground truth) and are reported separately in `mission_metrics.json`. The "static target" column of the noisy runs
covers the period after re-acquisition and after the target stops, so it also contains transient recovery. Figures: `results/vision/exp6_mission/mission_<scenario>.png`; time series `timeseries_<scenario>.csv`. During the occlusion, the vehicle first coasts, then hovers, then climbs (SEARCH),
and the world error grows to ≈ 1.3 m because the target keeps moving while unseen; it is re-acquired and the error returns below 10 cm within about 3 s.

## 20. Feedback-control experiments (NumPy simulator; sensor noise σ_ξ 1 cm, σ_v 2 cm/s, σ_η 0.3°, σ_ω 0.01 rad/s; PID and SMC share reference, initial state, disturbances and noise)
These results come from the stored `results/metrics/*.json`; re-running experiments 1–8 reproduces them (Sec. 24).

**Exp 1 — nominal surveillance mission (44 s)** (`results/metrics/exp1_nominal.*`)

| Metric | Cascaded PID | Sliding Mode |
|---|---|---|
| Position RMSE (m) | **0.0143** | 0.0157 |
| Max error airborne (m) | **0.0158** | 0.0269 |
| Max error incl. take-off (m) | 0.0667 | **0.0653** |
| Attitude error RMS (deg) | **2.15** | 2.35 |
| Rotor effort ∫‖f‖² dt | **1160** | 1164 |
| Final error after landing (m) | **0.039** | 0.064 |

**Exp 2 — disturbance rejection (hover 3 m, disturbance at 6 s)**

| Scenario | Metric | PID | SMC |
|---|---|---|---|
| A: 10 m/s step wind | max deviation (m) / mean error last 2 s (m) | **0.081** / **0.004** | 0.094 / 0.089 |
| B: 12 m/s 1−cos gust | max deviation (m) | **0.085** | 0.096 |
| C: 5.7 N force pulse 1.5 s | max deviation (m) / recovery to 5 cm (s) | **0.269** / 2.78 | 0.326 / **0.58** |
| D: 0.13 N m torque pulse | max deviation (m) | **0.030** | 0.049 |

**Exp 3 — challenging conditions:** start 2.1 m off with 25°/−20° tilt and 60° yaw error: settling to 10 cm 1.25 s (PID) / 1.97 s (SMC); +35 % payload: RMSE after payload 0.059 / 0.204 m; mission flown 1.5× faster: RMSE 0.055 / 0.079 m.
**Interpretation:** nominally equal; PID's integrator wins for constant disturbances (wind, payload); SMC has no integrator and keeps a residual that matches the boundary-layer prediction (8.9 cm); SMC recovers faster after short pulses while its gain is not exceeded. SMC does not outperform PID overall here.
**Exp 4–8** (feed-forward modes, saturation, anti-windup, challenging references, PID vs SMC by class): summarised in `docs/FEEDBACK_CONTROL_GUIDE.md` and `results/metrics/exp4…exp8*.md` (e.g. anti-windup: 25 m step overshoot 0.47 m with vs 64 m without; rotors saturate only at f_min, 1–5 % of the time in violent manoeuvres, never at f_max).

## 21. Planning, trajectory and anomaly experiment (`experiments/run_experiment3_obstacle_avoidance.py`, `results/metrics/exp3_obstacle_avoidance.*`)
Start→goal: A\* 22.10 m (482 ms stored, 468 ms re-run), RRT\* raw 28.96 ± 2.39 m over 10 seeds (169 ms stored, 159 ms re-run), RRT\* shortcut 23.24 ± 0.97 m (only the timings differ between the stored and re-run results, they are machine-dependent). Min-snap survey route, clearance before → after refinement 0.359 → 0.625 m (A\*), 0.249 → 0.644 m (RRT\*); max required tilt 29.3°; flown RMSE 0.0044 / 0.0042 m (PID/SMC, A\* route);
minimum flown clearance 0.627 m (robot radius 0.325 m). The gimbal-camera anomaly-geolocation run (119 detections, all 4 targets, best errors 1.2–6.1 cm) uses the older ground-plane geolocation pipeline with seeded pixel noise.

## 22. MuJoCo model, demo and the vision work
`models/quadcopter.xml` and `hoverwise/mujoco_env/mujoco_sim.py` provide an independent physics model with individually rotating propellers and a gimbal camera. The recorded MuJoCo demo (`results/demo/demo_summary.json`, PID): 33.3 s, max altitude 2.50 m, position RMSE 2.0 mm, max roll/pitch 15.5°, touchdown vertical speed −0.0015 m/s
(touchdown at about 0.2 m height), gimbal servo error p95 2.0°, mean anomaly line-of-sight error 0.53°. These are stored results of `run_demo.py`.
**Planned flight in MuJoCo** (`run_planned_demo.py`, `hoverwise/mujoco_env/planned_flight.py`): A* route → clearance-checked minimum-snap trajectory → PID or SMC → constrained allocation → MuJoCo, from take-off around pillars and trees to a viewpoint at the red vehicle, hover, planned return and landing. Measured in MuJoCo 4.0.1 (36.6 s): position RMSE 1.7 mm (PID) / 4.1 mm (SMC), max tilt 16.7° / 17.0°, minimum flown clearance 0.547 / 0.545 m (required 0.45 m), rotor thrust 0.298–3.35 N; `tests/test_planned_demo.py` repeats the flight in MuJoCo. A fixed downward camera with the IBVS camera geometry is added to the generated scene as a viewpoint only.
The demos' gimbal
tracks the target with a **scripted** servo and is **not** IBVS. IBVS is validated in the NumPy simulator only; integrating IBVS into MuJoCo was not attempted because it could not be verified here, so the NumPy vision simulation and the MuJoCo demo remain **two separate validation environments**.
Cross-engine checks without MuJoCo: conventions and MJCF actuator geometry are tested; a stand-in engine (not MuJoCo) agrees with the NumPy model to ≤ 0.35 mm in open loop. The stored `results/metrics/verification_mujoco.json` reports `engine: MuJoCo 3.17.0` and `is_real_mujoco: true` (the team's run of `experiments/run_mujoco_verification.py`); it was not regenerated here.

## 23. IBVS vs PBVS demo UI — `ui/`
`python ui/app.py` serves a Flask page on http://127.0.0.1:8000 with three controls: IBVS / PBVS mode, START DEMO and RESET, plus two
scenario switches (0.6 m GPS bias, hiding the target for 10–13 s). It runs Vision Experiment 5 with the scenario constants imported from
`experiments/vision/run_vision_exp5_position_vs_vision.py`: IBVS uses `simulate_vision_tracking`, PBVS the position-based baseline
`simulate_position_tracking`. The finished run is replayed: camera image with the OpenCV detection, centroid, desired image point and
image error; target status; true position error; one comparison plot of both modes. Modes can be switched during playback. Nothing is
hard-coded: `tests/test_ui_demo.py` checks that the demo reproduces the stored Exp 5 errors and the target-loss sequence.

## 24. Testing and verification
`python -m pytest -q tests` from the repository root runs 227 tests, including the MuJoCo model and bridge tests when MuJoCo is installed
(they are skipped otherwise). Experiments 1–8, the planning experiment and vision experiment 1 were re-run during development and reproduced
the stored metrics (planning wall-clock times excepted); vision experiment 6 and the hover validation are seeded and re-checked by the tests.
`run_all_experiments.py` rewrites `results/metrics_summary.json`.

## 25. Limitations, corrections and future work
### 25.1 Limitations
No state estimator (true state + white noise); synthetic images only (no lens distortion, motion blur, rolling shutter, lighting change, clutter or look-alike targets); one target; the camera looks straight down (a target near the edge can be lost during tilting); no touchdown/contact logic (hover and mission landings stop a few centimetres above the ground in the plant because of ground effect);
the vision landing is position-based; the ground clamp is not contact dynamics; SMC has no integral action; the attitude loop uses Euler angles (valid under the 30° limit); stability is not proven (Sec. 15); the metrics are single-seed for the mission demo (the earlier vision experiments use 5 seeds);
the noisy-mission tracking errors (12–17 cm) are larger than the clean ones and are not tuned further; results are simulation results and do not establish real-world readiness.
### 25.2 Future work
IBVS inside MuJoCo; a state estimator; multiple seeds and a parameter sweep for the mission; visual landing; hardware-in-the-loop camera.
---

## Appendix A. Experiment table

| # | Experiment | Environment | Objective | Initial condition | Controller | Disturbance | Noise | Metrics | Results |
|---|---|---|---|---|---|---|---|---|---|
| E1 | Nominal mission | NumPy sim | tracking accuracy | ground, rest | PID, SMC | none | sensor noise, seed | RMSE, IAE/ISE/ITAE, attitude, effort | `results/metrics/exp1_nominal.*` |
| E2 | Disturbance rejection | NumPy sim | rejection/recovery | hover 3 m | PID, SMC | wind, gust, force, torque pulse | sensor noise | max deviation, recovery | `exp2_disturbances.*` |
| E3 | Challenging conditions | NumPy sim | robustness | large initial error, payload, 1.5× speed | PID, SMC | payload | sensor noise | settling, overshoot, RMSE | `exp3_challenging.*` |
| E3b | Planning → flight → anomalies | NumPy sim | planner-derived flight | ground | PID, SMC | — | pixel noise | length, clearance, tilt, RMSE | `exp3_obstacle_avoidance.*` |
| E4–E8 | feed-forward, saturation, anti-windup, challenging refs, PID vs SMC | NumPy sim | controller studies | various | PID, SMC | various | sensor noise | see guide | `exp4…exp8*.*` |
| H1 | **Hover validation** | NumPy sim | equilibrium, disturbance recovery, landing | ground | PID, SMC | none / 1 N / 3 N / torque | none / sensor noise | hover RMSE, tilt, T/mg, rotor thrust, deviation, settling | `results/hover/` |
| V1–V5 | IBVS offset, 16 starts, disturbances, PID vs SMC, position vs vision | NumPy sim + synthetic camera + OpenCV detector | closed-loop IBVS | see guide | PID (SMC in V4) | wind, gust, occlusion, dropout, latency | image + sensor noise | de-rotated pixel error, convergence, world error | `results/vision/` |
| **V6** | **End-to-end vision mission** | NumPy sim + synthetic camera + OpenCV detector | take-off → IBVS → loss/recovery → landing | pad (−1.6, −1.2), ground | PID, SMC | target motion, occlusion | pixel noise, dropout, latency, sensor noise | image-space and world-space errors, loss events, landing | `results/vision/exp6_mission/` |
| M1 | MuJoCo flight demo | MuJoCo (stored result) | demo of full mission | pad | PID | none | none | RMSE, gimbal error | `results/demo/` |
| M2 | MuJoCo verification | MuJoCo (stored) / stand-in | cross-engine check | hover | PID | — | — | open/closed-loop difference | `results/metrics/verification_*.json` |

## Appendix B. Individual contributions

| Member | Contribution |
|---|---|
| **Rishika** | 3-D A\* and RRT\*, minimum-snap/jerk trajectories, benchmarking scripts |
| **Charitha Sri** | forward kinematics, Jacobians, differential-flatness solver, camera projection and ground geolocation |
| **Shreedhanvi** | 12-state dynamics, RK4, MuJoCo MJCF model, MuJoCo bridge and cross-engine verification |
| **Maanya Sri** | cascaded PID and SMC, constrained allocation, tuning, experiments, metrics, vision (IBVS) extension |

