"""
Hover validation experiment, independent of the surveillance mission.

Sequence (NumPy simulator: feedback controller + constrained rotor allocation + RK4 plant):

    1 take off   rest on the ground -> rest at (0, 0, z_hover)           (minimum-snap reference)
    2 hover      stationary hover, position and yaw held
    3 disturb    small external force / torque pulse while hovering
    4 recover    return to the hover set-point and settle
    5 land       minimum-snap descent to the ground, then sit on the ground

Ideal-hover equilibrium (checked in tests/test_hover.py):

    p = p_d,  v = 0,  phi = theta = 0,  omega = 0,
    collective thrust  T = m g,   rotor thrust  f_i = m g / 4,   rotor speed  w_i = sqrt(m g / (4 k_t)),
    torques  tau = 0.

The simulated run departs from this ideal through sensor noise, motor lag, rotor gyro, drag,
ground effect near the floor (z < 0.6 m) and the disturbance pulse, so hover metrics are computed
on the true simulated state and compared with the ideal values.

`run_hover` is the entry point used by the experiment script, the tests and the UI.
"""

from dataclasses import dataclass, field

import numpy as np

from hoverwise.simulation import disturbances as D
from hoverwise.simulation import metrics as M
from hoverwise.allocation import RotorAllocator
from hoverwise.control.controllers import CascadedPIDController, SlidingModeController
from hoverwise.dynamics import QuadcopterDynamics, QuadcopterParams
from hoverwise.planning.references import Mission
from hoverwise.simulation.runner import simulate_mission

SENSOR_NOISE = dict(pos=0.01, vel=0.02, att=np.deg2rad(0.3), gyro=0.01)     # same as experiments/common.py
CONTROLLERS = {"pid": CascadedPIDController, "smc": SlidingModeController}
TOUCHDOWN_HEIGHT_M = 0.10


@dataclass
class HoverConfig:
    z_hover: float = 2.0                  # m
    yaw_hover: float = 0.0                # rad
    takeoff_speed: float = 0.8            # m/s average (min-snap, >= 1 s)
    t_hover_pre: float = 6.0              # s of hover before the disturbance
    t_hover_post: float = 8.0             # s of hover after the disturbance starts
    landing_speed: float = 0.35           # m/s average
    t_ground: float = 2.0                 # s on the ground at the end
    force_pulse: tuple = (0.0, 0.0, 0.0)  # N, world frame
    torque_pulse: tuple = (0.0, 0.0, 0.0)  # N m, body frame
    pulse_duration: float = 0.5           # s
    noise: dict = field(default_factory=lambda: dict(SENSOR_NOISE))   # None -> noise free
    seed: int = 42
    dt: float = 0.01
    settle_tol: float = 0.05              # m, recovery band (same as Experiment 2)
    settle_tol_tight: float = 0.02        # m

    @property
    def has_disturbance(self):
        return bool(np.any(np.asarray(self.force_pulse) != 0) or np.any(np.asarray(self.torque_pulse) != 0))


def build_hover_mission(cfg: HoverConfig):
    """Returns (mission, timeline) - timeline holds the phase boundaries in seconds."""
    m = Mission([0.0, 0.0, 0.0], cfg.yaw_hover)
    m.move([0.0, 0.0, cfg.z_hover], speed=cfg.takeoff_speed)
    t_takeoff_end = m.total_time
    m.hover(cfg.t_hover_pre + cfg.t_hover_post)
    t_land_start = m.total_time
    m.move([0.0, 0.0, 0.0], speed=cfg.landing_speed)
    t_land_end = m.total_time
    m.hover(cfg.t_ground)
    t_dist_on = t_takeoff_end + cfg.t_hover_pre
    return m, dict(t_takeoff_end=t_takeoff_end, t_dist_on=t_dist_on, t_dist_off=t_dist_on + cfg.pulse_duration,
                   t_land_start=t_land_start, t_land_end=t_land_end, t_end=m.total_time)


def hover_metrics(sim: dict, cfg: HoverConfig, tl: dict, params: QuadcopterParams, allocator: RotorAllocator) -> dict:
    """Hover, disturbance-recovery, actuator, take-off and landing metrics of one run."""
    t = sim["t"]
    m, g = params.mass, params.gravity
    p_des = sim["pos_des"]
    e = np.linalg.norm(p_des - sim["pos"], axis=1)
    speed = np.linalg.norm(sim["vel"], axis=1)
    eta = sim["eta"]
    yaw_err = M.wrap(eta[:, 2] - cfg.yaw_hover)
    T = sim["u_virtual"][:, 0]
    f = sim["rotor_thrust_cmd"]
    f_min, f_max = allocator.f_min, allocator.f_max
    at_limit = np.any((f <= f_min + 1e-6) | (f >= f_max - 1e-6), axis=1)

    def win(a, b):
        return (t >= a) & (t < b)

    pre = win(tl["t_takeoff_end"] + 1.0, tl["t_dist_on"])          # stationary hover before the disturbance
    hov = win(tl["t_takeoff_end"], tl["t_land_start"])             # whole hover phase incl. disturbance
    air = win(0.0, tl["t_land_start"])
    rms = lambda x: float(np.sqrt(np.mean(np.asarray(x) ** 2)))

    out = dict(
        finite=bool(sim["finite"]),
        # ---- stationary hover before the disturbance (ideal-hover comparison)
        hover_pos_rmse_m=rms(e[pre]), hover_pos_max_m=float(np.max(e[pre])),
        hover_vel_rmse_mps=rms(speed[pre]), hover_vel_max_mps=float(np.max(speed[pre])),
        hover_roll_max_deg=float(np.rad2deg(np.max(np.abs(eta[pre, 0])))),
        hover_pitch_max_deg=float(np.rad2deg(np.max(np.abs(eta[pre, 1])))),
        hover_roll_pitch_rmse_deg=float(np.rad2deg(rms(eta[pre, :2]))),
        hover_yaw_err_max_deg=float(np.rad2deg(np.max(np.abs(yaw_err[pre])))),
        hover_thrust_ratio_mean=float(np.mean(T[pre]) / (m * g)),
        hover_thrust_dev_max_N=float(np.max(np.abs(T[pre] - m * g))),
        hover_thrust_dev_rms_N=rms(T[pre] - m * g),
        hover_rotor_thrust_mean_over_mg4=float(np.mean(f[pre]) / (m * g / 4.0)),
        hover_rotor_thrust_spread_N=float(np.max(f[pre].max(axis=1) - f[pre].min(axis=1))),
        # ---- whole hover phase (includes the disturbance and the recovery)
        phase_pos_rmse_m=rms(e[hov]), phase_pos_max_m=float(np.max(e[hov])),
        phase_vel_max_mps=float(np.max(speed[hov])),
        phase_roll_pitch_max_deg=float(np.rad2deg(np.max(np.abs(eta[hov, :2])))),
        phase_yaw_err_max_deg=float(np.rad2deg(np.max(np.abs(yaw_err[hov])))),
        phase_thrust_dev_max_N=float(np.max(np.abs(T[hov] - m * g))),
        # ---- actuators
        rotor_thrust_min_N=float(f[air].min()), rotor_thrust_max_N=float(f[air].max()),
        rotor_thrust_limits_N=[float(f_min), float(f_max)],
        rotor_speed_max_rad_s=float(sim["rotor_speeds"][air].max()),
        rotor_speed_limit_rad_s=float(params.max_rotor_speed),
        rotor_saturation_fraction_hover=float(np.mean(at_limit[pre])),
        rotor_saturation_fraction_airborne=float(np.mean(at_limit[air])),
        rotor_saturation_fraction_flight=float(np.mean(at_limit)),
        alloc_saturation_fraction_flight=float(np.mean(sim["alloc_sat"])),
        torque_clip_fraction_flight=float(np.mean(np.any(sim["torque_sat"], axis=1))),
        # ---- take-off
        takeoff_overshoot_m=float(max(0.0, np.max(sim["pos"][win(0.0, tl["t_takeoff_end"] + 1.0), 2]) - cfg.z_hover)),
        takeoff_settle_time_s=M.settling_time(t, np.abs(sim["pos"][:, 2] - cfg.z_hover), cfg.settle_tol,
                                              t_from=0.0, t_to=tl["t_dist_on"]),
    )
    if cfg.has_disturbance:
        a, b = tl["t_dist_on"], tl["t_dist_off"]
        post = win(a, tl["t_land_start"])
        out.update(
            disturbance_max_deviation_m=float(np.max(e[post])),
            disturbance_max_speed_mps=float(np.max(speed[post])),
            disturbance_max_tilt_deg=float(np.rad2deg(np.max(np.abs(eta[post, :2])))),
            settle_time_5cm_s=M.settling_time(t, e, cfg.settle_tol, t_from=b, t_to=tl["t_land_start"]),
            settle_time_2cm_s=M.settling_time(t, e, cfg.settle_tol_tight, t_from=b, t_to=tl["t_land_start"]),
            final_hover_error_m=float(np.mean(e[win(tl["t_land_start"] - 1.0, tl["t_land_start"])])),
        )
    land = win(tl["t_land_start"], tl["t_land_end"] + 1.0)
    vz = sim["vel"][:, 2]
    # Touchdown = first sample in the landing phase with height <= TOUCHDOWN_HEIGHT_M. There is no
    # touchdown logic (and the SMC has no integral action), so the vehicle may settle a few cm above
    # z = 0 because of ground effect; the final height is reported separately.
    ground = np.flatnonzero((t >= tl["t_land_start"]) & (sim["pos"][:, 2] <= TOUCHDOWN_HEIGHT_M))
    out.update(
        landing_max_descent_speed_mps=float(-np.min(vz[land])),
        landing_touchdown_height_threshold_m=TOUCHDOWN_HEIGHT_M,
        landing_touchdown_vz_mps=float(vz[ground[0]]) if len(ground) else float("nan"),
        landing_touchdown_time_s=float(t[ground[0]]) if len(ground) else float("nan"),
        final_height_m=float(sim["pos"][-1, 2]),
        final_xy_error_m=float(np.linalg.norm(sim["pos"][-1, :2])),
        final_tilt_deg=float(np.rad2deg(np.max(np.abs(eta[-1, :2])))),
    )
    return out


def run_hover(controller: str = "pid", cfg: HoverConfig = None, params: QuadcopterParams = None) -> dict:
    """Runs the hover sequence with controller 'pid' or 'smc'. Returns the log of
    runner.simulate_mission plus `metrics`, `timeline` and `config`."""
    cfg = cfg or HoverConfig()
    params = params or QuadcopterParams()
    mission, tl = build_hover_mission(cfg)
    ctrl = CONTROLLERS[controller](QuadcopterParams())
    dist = {}
    if np.any(np.asarray(cfg.force_pulse) != 0):
        dist["force_dist_fn"] = D.pulse(cfg.force_pulse, tl["t_dist_on"], tl["t_dist_off"])
    if np.any(np.asarray(cfg.torque_pulse) != 0):
        dist["dist_torque_fn"] = D.pulse(cfg.torque_pulse, tl["t_dist_on"], tl["t_dist_off"])
    sim = simulate_mission(mission, ctrl, QuadcopterDynamics(params), dt=cfg.dt, measurement_noise=cfg.noise,
                           noise_seed=cfg.seed, **dist)
    sim["timeline"], sim["config"], sim["controller_kind"] = tl, cfg, controller
    sim["metrics"] = hover_metrics(sim, cfg, tl, params, ctrl.allocator)
    return sim
