# Hoverwise — 6-DOF Quadcopter Modelling, Control and Vision-Based Control

**Robot Modeling and Control AI4000 Course Project· Group 1** — Shreedhanvi, Rishika, Maanya Sri, Charitha Sri

Hoverwise is a **simulation** of a six-degree-of-freedom quadcopter for aerial surveillance. It models the vehicle from
first principles, plans and tracks collision-free trajectories with two feedback controllers, and closes the loop through a
synthetic downward camera with image-based visual servoing (IBVS), compared against a position-based baseline (PBVS).

> Everything is simulated. No hardware was flown and no real camera images were used; the camera is a synthetic renderer.

## Submission contents

| Deliverable | Where |
|---|---|
| Technical report (problem, assumptions, method, results, limitations, conclusions, contributions) | [`Hoverwise_Technical_Report.pdf`](Hoverwise_Technical_Report.pdf) (LaTeX source: `report/main.tex` + `report/figures/`) |
| Source code | `hoverwise/` (algorithms, NumPy), `experiments/`, `ui/`, `models/quadcopter.xml`, `run_*.py` |
| Instructions for execution | this README (Setup, Live demo, Experiments, Tests) |
| Plots and quantitative results | `results/` (metrics as `.json` / `.md`, figures as `.png`) |
| Live demonstration | `python run_planned_demo.py` (MuJoCo) and `python ui/app.py` (IBVS vs PBVS) |
| Presentation | `presentation/` |
| Full derivations and detailed notes | `docs/` (`HOVERWISE_MATHEMATICAL_MODEL.pdf`, `REPORT.md`, guides) |

Core algorithms (kinematics, Jacobians, inverse kinematics, dynamics, allocation, A*/RRT*, trajectory generation, PID/SMC,
IBVS) are our own NumPy code. MuJoCo provides physics, the MJCF model and the viewer; OpenCV only segments camera images.

## What Hoverwise demonstrates

| Course topic | In Hoverwise | Code |
|---|---|---|
| Description in space, rigid motion | world / body / camera frames, ZYX rotation matrices, homogeneous transforms | `hoverwise/kinematics.py` |
| Forward kinematics | rotor and camera poses from the body pose | `hoverwise/kinematics.py`, `hoverwise/vision/camera.py` |
| Velocity kinematics | analytical Jacobian ω = W(η) η̇, singularity at θ = ±90° | `hoverwise/kinematics.py` |
| Inverse kinematics (underactuated) | flat outputs (x, y, z, ψ), desired attitude from the thrust direction | `hoverwise/kinematics.py` |
| Path planning | 3-D A* and RRT* around inflated obstacles | `hoverwise/planning/path_planning.py` |
| Trajectory planning | minimum-snap (degree 7) and minimum-jerk (degree 5) polynomials, time scaling | `hoverwise/planning/trajectory.py` |
| Forward and inverse dynamics | 12-state Newton–Euler model + RK4; flatness; constrained rotor allocation | `hoverwise/dynamics.py`, `hoverwise/allocation.py` |
| Feedback control | cascaded PID with computed-torque attitude loop; sliding-mode control | `hoverwise/control/controllers.py` |
| Vision-based control | pinhole camera, OpenCV HSV detection, PI-IBVS, PBVS baseline, target loss | `hoverwise/vision/` |

The full mathematics is in [`docs/HOVERWISE_MATHEMATICAL_MODEL.pdf`](docs/HOVERWISE_MATHEMATICAL_MODEL.pdf).

## Architecture

**Flight pipeline**

```
Path planning (A*/RRT*) → Trajectory generation (min-snap) → Feedback control (PID / SMC) → Rotor allocation → Quadcopter dynamics (RK4)
                                                                     ↑                                                   │
                                                                     └──────────────── measured state ←──────────────────┘
```

**Vision pipeline (IBVS)**

```
Camera image → OpenCV detection → Image features s → IBVS (e = s − s*) → Velocity commands → Feedback controller → …
      ↑                                                                                                        │
      └────────────────────── the vehicle's motion changes what the camera sees ←──────────────────────────────┘
```

**PBVS baseline.** For comparison, the same controller is given the target's position and flies to a point above it
using its own (GPS) position. The camera is only recorded. A GPS bias therefore moves the PBVS vehicle off the target,
while IBVS, which measures the error in the image, is unaffected. Note that a textbook PBVS estimates the target pose from
the image; this baseline is given it.

Rates: plant and controller 100 Hz; camera, detector and IBVS 25 Hz.

## Repository structure

```text
Hoverwise_Final_Submission/
├── hoverwise/                    the Python package
│   ├── kinematics.py             frames, rotations, Jacobians, flatness, allocation matrix
│   ├── dynamics.py               12-state model, RK4, motor lag, ground effect, rotor gyro, drag
│   ├── allocation.py             constrained rotor allocation (thrust limits)
│   ├── control/                  controllers.py (PID, SMC), tuning.py
│   ├── planning/                 path_planning.py, trajectory.py, pipeline.py, references.py
│   ├── simulation/               runner.py (flight loop), disturbances.py, metrics.py, hover.py
│   ├── vision/                   camera.py, detection.py, ibvs.py, simulation.py, mission.py, metrics.py, anomaly_detection.py
│   ├── mujoco_env/               MuJoCo bridge, rigid-body stand-in, planned flight and scripted demo flight
│   ├── manual/                   manual flying in MuJoCo: pilot.py (command → reference, telemetry), dashboard.py (Tkinter)
│   └── plots/                    plotting helpers
├── experiments/                  feedback-control experiments 1–8, planning, hover, tuning, MuJoCo verification
│   └── vision/                   vision experiments 1–6 and IBVS tuning
├── ui/                           IBVS vs PBVS demo (Flask): app.py, demo.py, static/index.html
├── tests/                        227 automated tests
├── models/quadcopter.xml         MuJoCo model
├── results/                      figures, metrics and configs of the experiments
├── docs/                         mathematical model (PDF + LaTeX), report, control / planning / vision guides
├── presentation/                 final presentation (.pptx, .pdf)
├── run_all_experiments.py        runs all flight experiments
├── run_all_vision_experiments.py runs all vision experiments
├── run_planned_demo.py           MuJoCo demo: A* route → min-snap → PID / SMC → allocation → MuJoCo
├── run_demo.py                   MuJoCo square-route demo with the gimbal sweep
├── run_manual_control.py         manual flying in MuJoCo with a Tkinter dashboard
└── requirements.txt
```

## Setup

Python 3.10 or newer (developed with 3.13). From this folder:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

MuJoCo is needed only for `run_planned_demo.py`, `run_demo.py`, `run_manual_control.py`, `experiments/run_mujoco_verification.py` and the MuJoCo tests (skipped when it is
missing). Everything else, including the UI, needs NumPy, SciPy, Matplotlib, OpenCV and Flask.

## Run

### IBVS vs PBVS demo (UI)

```bash
python ui/app.py                    # then open http://127.0.0.1:8000
```

Choose **IBVS** or **PBVS**, press **START DEMO**, and switch modes during the run. With the 0.6 m GPS-bias switch on (default),
the PBVS camera shows the target drifting about 45 px off the desired point while IBVS keeps it centred. Turn on *Hide the target*
to see IBVS go LOST → SEARCHING → TRACKING. The demo is Vision Experiment 5 run live; the two default runs are computed at start-up
(about 15 s).

### Flight simulation and experiments

```bash
python experiments/run_hover_validation.py                    # take-off, hover, 1 N / 3 N disturbance, landing
python experiments/run_experiment1_nominal.py                 # nominal surveillance mission, PID vs SMC
python experiments/run_experiment3_obstacle_avoidance.py      # A* / RRT* → min-snap / min-jerk → flight
python experiments/run_experiment8_pid_vs_smc.py              # PID vs SMC by disturbance class
python run_all_experiments.py                                 # experiments 1–8, planning, hover (+ MuJoCo check if installed)
```

### Vision experiments

```bash
python experiments/vision/run_vision_exp5_position_vs_vision.py   # IBVS vs PBVS under a 0.6 m GPS bias
python experiments/vision/run_vision_exp6_mission.py              # take-off → IBVS tracking → target loss → landing
python run_all_vision_experiments.py                              # vision experiments 1–6
```

Each script writes to `results/`. Re-running overwrites the stored figures and metrics with identical values (all runs are seeded).

| Experiment | Script | Results |
|---|---|---|
| 1 Nominal mission | `experiments/run_experiment1_nominal.py` | `results/metrics/exp1_nominal.*` |
| 2 Disturbance rejection | `experiments/run_experiment2_disturbances.py` | `exp2_disturbances.*` |
| 3 Challenging conditions | `experiments/run_experiment3_challenging.py` | `exp3_challenging.*` |
| 3 Planning → flight | `experiments/run_experiment3_obstacle_avoidance.py` | `exp3_obstacle_avoidance.*` |
| 4 Feedforward | `experiments/run_experiment4_feedforward.py` | `exp4_feedforward.*` |
| 5 Allocation and saturation | `experiments/run_experiment5_saturation.py` | `exp5_saturation.*` |
| 6 Anti-windup | `experiments/run_experiment6_antiwindup.py` | `exp6_antiwindup.*` |
| 7 Challenging references | `experiments/run_experiment7_challenging_trajectories.py` | `exp7_challenging_trajectories.*` |
| 8 PID vs SMC | `experiments/run_experiment8_pid_vs_smc.py` | `exp8_pid_vs_smc.*` |
| Hover validation | `experiments/run_hover_validation.py` | `results/hover/` |
| Vision 1–6 | `experiments/vision/run_vision_exp*.py` | `results/vision/` |
| Gain tuning | `experiments/run_tuning.py`, `experiments/vision/run_vision_tuning.py` | `results/tuning/`, `results/vision/tuning/` |
| MuJoCo planned flight | `run_planned_demo.py --headless [--controller smc]` | `results/demo/planned_demo_*` |
| MuJoCo demo / verification | `run_demo.py`, `experiments/run_mujoco_verification.py` | `results/demo/`, `results/mujoco/` |

### MuJoCo planned flight (needs MuJoCo) — the main MuJoCo demonstration

```bash
python run_planned_demo.py                          # viewer, real time, PID, chase camera
python run_planned_demo.py --controller smc         # sliding-mode controller
python run_planned_demo.py --camera body            # chase | closeup | overview | onboard | body | free
python run_planned_demo.py --headless               # no viewer: prints the metrics, writes results/demo/planned_demo_*
```

The project's own pipeline flown in MuJoCo physics: A* plans a route through pillars and trees
(`hoverwise/planning/path_planning.py`), `build_safe_trajectory` turns it into a clearance-checked, feasible
minimum-snap trajectory (`hoverwise/planning/pipeline.py`), the cascaded PID or SMC computes the desired thrust and
attitude (flatness) and the torques (computed-torque attitude loop), the constrained allocator converts them to four
rotor thrusts, and MuJoCo integrates the motion. The vehicle takes off, flies to a viewpoint next to the red vehicle,
hovers, flies a second planned route back and lands. Code: `hoverwise/mujoco_env/planned_flight.py`.

Measured in MuJoCo 4.0.1 (36.6 s flight):

| | PID | SMC |
|---|---|---|
| position RMSE / max error | 1.7 mm / 8.2 mm | 4.1 mm / 6.8 mm |
| goal-hover RMSE | 0.5 mm | 4.3 mm |
| max roll / pitch | 16.7° | 17.0° |
| min clearance flown (required 0.45 m, vehicle radius 0.325 m) | 0.547 m | 0.545 m |
| rotor thrust range (limits 0.298–12 N) | 0.298–3.35 N | 0.298–3.35 N |

**Camera.** The gimbal is **scripted** to point at the known position of the red vehicle; this demo does not use camera
images and does **not** run IBVS. IBVS runs in the NumPy vision simulation (`ui/`, `hoverwise/vision/`). The generated
scene adds a fixed downward camera `body_down` with the IBVS camera geometry (5 cm below the centre of mass, image top =
vehicle nose; checked against `OnboardCamera` in `tests/test_planned_demo.py`) so that view can be shown with
`--camera body`; the gimbal housing hides the top of that image. It is added only to the generated scene
(`results/demo/planned_scene.xml`), so `models/quadcopter.xml` and `run_demo.py` are unchanged.

### MuJoCo square-route demo (needs MuJoCo)

```bash
python run_demo.py --controller pid --camera chase
```

Take-off, gimbal sweep, a 3 m square with a yaw turn and landing, with the same scripted gimbal (not IBVS).

### Manual flight in MuJoCo (needs MuJoCo and Tkinter)

```bash
python run_manual_control.py
```

Opens the MuJoCo viewer and a dashboard with sliders for forward / lateral / vertical velocity (m/s), roll / pitch tilt (deg) and yaw (deg),
and buttons ARM / TAKE OFF (2 s climb), HOVER, LAND, RESET and EMERGENCY STOP. The pilot sets references, never rotor thrusts:
`hoverwise/manual/pilot.py` turns the commands into a smooth reference (velocities integrate into position; a tilt target becomes
the acceleration it produces, g tan θ forward and −g tan φ sideways) and the cascaded PID controller, rotor allocation and MuJoCo fly it.

### Tests

```bash
python -m pytest -q tests
```

## Main results (simulation)

| | Result |
|---|---|
| Nominal tracking (Exp 1) | position RMSE 1.4 cm (PID) / 1.6 cm (SMC) |
| Disturbances (Exp 2, 8) | PID better for constant wind; SMC recovers faster after short pulses (0.58 s vs 2.78 s) |
| Hover with a 1 N pulse | max deviation 4.9 cm (PID) / 5.8 cm (SMC), back within 2 cm in about 0.3 s |
| Planning (Exp 3) | A* 22.10 m; RRT* 28.96 ± 2.39 m raw, 23.24 ± 0.97 m shortcut; max required tilt 29.3° |
| IBVS vs PBVS, 0.6 m GPS bias (Vision Exp 5) | PBVS 0.61 m horizontal error, IBVS 6–7 mm |
| Vision mission (Vision Exp 6) | target re-acquired after a 3.5 s occlusion; world RMSE 0.117 m while tracking |

Details: [`docs/REPORT.md`](docs/REPORT.md) and the three guides in `docs/`.

## Limitations

- Simulation only, with a synthetic camera and a simple scene; no hardware or real images.
- No state estimator: controllers use the true state plus white noise.
- The PBVS baseline is given the target position rather than estimating it from the image.
- The vision mission lands with the position controller, not visually; there is no contact model at touchdown.
- Stability is argued per loop (Lyapunov argument for SMC), not proven for the full cascade.
- The MuJoCo demos use a scripted gimbal; IBVS is not run in MuJoCo.

## Module names in the mathematical model PDF

The PDF's "Code:" lines use the original flat file names. They map to the package as follows:
`controllers` → `control/controllers`, `simulation` → `simulation/runner`, `planning_pipeline` → `planning/pipeline`,
`missions` and `references` → `planning/references`, `vision_camera` / `vision_target` / `vision_renderer` → `vision/camera`,
`vision_detection` / `vision_features` → `vision/detection`, `ibvs` / `vision_setpoints` → `vision/ibvs`,
`vision_simulation` → `vision/simulation`, `vision_mission` → `vision/mission`, `vision_metrics` → `vision/metrics`,
`mujoco_sim` / `mujoco_standin` / `demo_flight` → `mujoco_env/`, `*_plots`, `visualization` → `plots/`.
