"""
End-to-end vision-based flight mission on the NumPy simulator.

    TAKEOFF   position-based minimum-snap climb from the pad to a safe altitude
    ACQUIRE   hold at the safe altitude until the detector sees the target in N consecutive frames
    VISION    IBVS -> VisionSetpointGenerator -> the same feedback controller / allocation / RK4 plant;
              the IBVS state machine reports TRACKING | COAST | HOVER | SEARCH
    LAND      position-based minimum-snap descent over the current horizontal position (not a visual landing)

Only VISION uses the camera to generate motion commands. Logs use the format of
hoverwise/vision/simulation.py, so the same metrics, CSV writers and plots apply. Images are
rendered from the TRUE pose and the controller receives the noisy measured state; the target
position is used only by the renderer and the evaluation, never by the vehicle.

The evaluation separates IMAGE-space errors (virtual-camera pixel and feature errors on the
detected frames) from WORLD-space errors (position / yaw against the ground-truth pose that
centres the target at the desired height).
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from hoverwise.simulation import metrics as M
from hoverwise.vision.ibvs import IBVSController, IBVSGains
from hoverwise.planning.references import Mission
from hoverwise.vision.camera import OnboardCamera
from hoverwise.vision.detection import BlobDetection, ColorTargetDetector, TargetObservation
from hoverwise.vision.detection import DesiredFeatures, FeatureExtractor, wrap
from hoverwise.vision.camera import ImageDegradation, SyntheticCameraRenderer
from hoverwise.vision.ibvs import SetpointParams, VisionSetpointGenerator
from hoverwise.vision.simulation import VisionSimConfig, _disturbances, _finish, _log_step, _measure, _new_log, _plant_and_controller, _sigma, _take_frame
from hoverwise.vision.camera import VisualTarget

LOSS_MODES = ("COAST", "HOVER", "SEARCH")
LONG_LOSS_S = 0.5      # losses at least this long are reported as target-loss events


@dataclass
class MissionConfig:
    start_xy: tuple = (-1.6, -1.2)       # pad position (ground) [m]
    start_yaw: float = 0.0
    z_safe: float = 4.0                  # safe acquisition altitude of the body [m]
    takeoff_speed: float = 0.8           # m/s average (min-snap)
    acquire_frames: int = 5              # consecutive detections that engage IBVS
    acquire_timeout: float = 6.0         # s without acquisition -> abort and land
    t_land_cmd: float = 30.0             # earliest time landing may start (needs IBVS in TRACKING)
    landing_speed: float = 0.35          # m/s average
    t_ground: float = 2.0                # s kept on the ground after the descent
    t_max: float = 60.0                  # hard stop [s]


def line_then_stop(start=(0.0, 0.0), velocity=(0.4, 0.0), t_start=10.0, t_stop=26.0, **kw) -> VisualTarget:
    """Static until t_start, straight line at constant velocity until t_stop, static afterwards (heading = direction)."""
    s, v = np.array([*start, 0.0]), np.array([*velocity, 0.0])
    hd = float(np.arctan2(velocity[1], velocity[0]))
    return VisualTarget(center_fn=lambda t: s + v * min(max(t - t_start, 0.0), t_stop - t_start),
                        heading_fn=lambda t: hd, **kw)


def circle_then_stop(radius=2.0, speed=0.4, centre=(0.0, 0.0), t_start=10.0, t_stop=26.0, **kw) -> VisualTarget:
    """Static until t_start, circle (counter-clockwise, starts at `centre`) until t_stop, static afterwards."""
    w = speed / radius
    c = np.array([*centre, 0.0])
    ph = lambda t: w * min(max(t - t_start, 0.0), t_stop - t_start)
    return VisualTarget(center_fn=lambda t: c + np.array([radius * np.sin(ph(t)), radius * (1.0 - np.cos(ph(t))), 0.0]),
                        heading_fn=lambda t: ph(t), **kw)


def simulate_vision_mission(target: VisualTarget, controller, mcfg: MissionConfig = None, cfg: VisionSimConfig = None,
                            ibvs_gains: IBVSGains = None, setpoint_params: SetpointParams = None,
                            camera: OnboardCamera = None, degradation: ImageDegradation = None,
                            desired: DesiredFeatures = None, plant_params=None, callback=None) -> dict:
    """Runs the complete mission. `callback(k, t, state_dict)` (optional) is called every step (used by the UI)."""
    mcfg = mcfg or MissionConfig()
    cfg = cfg or VisionSimConfig(t_end=mcfg.t_max)
    camera = camera or OnboardCamera()
    desired = desired or DesiredFeatures(Z=cfg.Z_star)
    rng = np.random.default_rng(cfg.seed)
    renderer = SyntheticCameraRenderer(camera, target, degradation=degradation, seed=cfg.seed + 1)
    detector = ColorTargetDetector()
    extractor = FeatureExtractor(camera, target.r_main, desired)
    ibvs = IBVSController(camera, desired.Z, ibvs_gains)
    spg = VisionSetpointGenerator(setpoint_params)
    dyn = _plant_and_controller(controller, plant_params)
    sig, bias = _sigma(cfg.measurement_noise), np.asarray(cfg.position_bias, float)

    N = int(round(min(cfg.t_end, mcfg.t_max) / cfg.dt)) + 1
    every = max(1, int(round(1.0 / (cfg.camera_rate_hz * cfg.dt))))
    L, F = _new_log(N, (N + every - 1) // every)
    frames, queue = {}, deque()
    x = np.zeros(12)
    x[0:2], x[8] = mcfg.start_xy, mcfg.start_yaw
    p_safe = np.array([mcfg.start_xy[0], mcfg.start_xy[1], mcfg.z_safe])
    takeoff = Mission([*mcfg.start_xy, 0.0], mcfg.start_yaw).move(p_safe, speed=mcfg.takeoff_speed)
    land_ref, phase, t_phase0 = None, "TAKEOFF", 0.0
    ph = dict(t_takeoff_end=np.nan, t_acquired=np.nan, t_land_start=np.nan, t_end=np.nan, aborted=False)
    cmd, n_det, k_f, finite, ground_since, last_k = ibvs.last, 0, 0, True, None, 0
    zero3 = np.zeros(3)
    for k in range(N):
        t = k * cfg.dt
        last_k = k
        xm = _measure(x, sig, bias, rng)
        # camera frame
        if k % every == 0:
            img = renderer.render(t, x[0:3], x[6:9])
            obs = detector.detect(img)
            if cfg.detection_dropout > 0 and rng.random() < cfg.detection_dropout:
                obs = TargetObservation(BlobDetection(False), BlobDetection(False), 0)
            queue.append((obs, xm[6], xm[7]))
            obs_d, r_d, p_d_ = queue.popleft() if len(queue) > cfg.latency_frames else (
                TargetObservation(BlobDetection(False), BlobDetection(False), 0), 0.0, 0.0)
            feats = extractor.extract(obs_d, r_d, p_d_, Z_fallback=ibvs.Z_last)
            if phase == "ACQUIRE":
                n_det = n_det + 1 if feats.valid else 0
            if phase == "VISION":
                cmd = ibvs.update(feats, xm[8], xm[2], every * cfg.dt)
            uv_true, vis = renderer.true_pixel(t, x[0:3], x[6:9])
            F["t"][k_f], F["detected"][k_f], F["visible"][k_f], F["uv_true"][k_f] = t, feats.valid, vis, uv_true
            F["mode"][k_f] = cmd.mode if phase == "VISION" else phase
            if phase == "VISION":
                F["v_cmd"][k_f], F["psi_rate_cmd"][k_f] = cmd.v_world, cmd.psi_rate
            if feats.valid:
                F["uv"][k_f], F["e_px"][k_f], F["e_px_v"][k_f] = (feats.u, feats.v), feats.e_px, feats.e_px_v
                F["s"][k_f], F["e"][k_f], F["Z_hat"][k_f] = feats.s, feats.e, feats.Z_hat
                F["partial"][k_f], F["marker"][k_f] = feats.partial, feats.alpha_valid
            if _take_frame(t, every * cfg.dt, cfg.record_frames, frames):
                frames[round(t, 3)] = dict(image=img, obs=obs, feats=feats, uv_star=(extractor.u_star, extractor.v_star))
            k_f += 1
        # phase transitions
        if phase == "TAKEOFF" and t >= takeoff.total_time:
            phase, t_phase0, ph["t_takeoff_end"] = "ACQUIRE", t, t
        if phase == "ACQUIRE":
            if n_det >= mcfg.acquire_frames:
                phase, t_phase0, ph["t_acquired"] = "VISION", t, t
                ibvs.reset()
                spg.reset(xm[0:3], xm[8])
                cmd = ibvs.last
            elif t - t_phase0 > mcfg.acquire_timeout:
                ph["aborted"] = True
                phase, t_phase0 = "LAND_PENDING", t
        if (phase == "VISION" and t >= mcfg.t_land_cmd and cmd.mode == "TRACKING") or phase == "LAND_PENDING":
            p0 = np.array([xm[0], xm[1], max(xm[2], 0.3)])
            land_ref = Mission(p0, xm[8]).move([p0[0], p0[1], 0.0], speed=mcfg.landing_speed).hover(mcfg.t_ground)
            phase, t_phase0, ph["t_land_start"] = "LAND", t, t
        # reference for this step
        if phase == "TAKEOFF":
            r = takeoff.evaluate(t)
            ref = (r.pos, r.vel, r.acc, r.yaw, r.jerk, r.yaw_rate)
        elif phase in ("ACQUIRE", "LAND_PENDING"):
            ref = (p_safe, zero3, zero3, mcfg.start_yaw, zero3, 0.0)
        elif phase == "VISION":
            p_d, v_d, a_d, psi_d, j_d, psi_rate_d = spg.step(cmd.v_world, cmd.psi_rate, xm[0:3], xm[8], cfg.dt)
            ref = (p_d, v_d, a_d, psi_d, j_d, psi_rate_d)
        else:  # LAND
            r = land_ref.evaluate(t - t_phase0)
            ref = (r.pos, r.vel, r.acc, r.yaw, r.jerk, r.yaw_rate)
        p_d, v_d, a_d, psi_d, j_d, psi_rate_d = ref
        u, diag = controller.compute_control(t, cfg.dt, xm, p_d, v_d, a_d, psi_d, j_d=j_d, psi_rate_d=psi_rate_d)
        _log_step(L, k, x, p_d, v_d, psi_d, u, diag, target, t, desired.Z, camera, cmd.mode if phase == "VISION" else phase)
        if callback is not None:
            callback(k, t, dict(x=x, phase=phase, mode=L["mode"][k], cmd=cmd, u=u, diag=diag, p_d=p_d))
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(x))):
            finite = False
            break
        wind, tau_d, f_d = _disturbances(cfg, t, x)
        x = dyn.step_rk4(t, x, u, cfg.dt, wind_inertial=wind, disturbance_torque=tau_d, disturbance_force=f_d)
        if phase == "LAND" and t - t_phase0 >= land_ref.total_time:
            ph["t_end"] = t
            break
    if not finite:
        res = _finish(L, F, frames, last_k, N, cfg, False, "mission", controller)
    else:
        res = _finish(L, F, frames, last_k, last_k + 1, cfg, True, "mission", controller)
    if np.isnan(ph["t_end"]):
        ph["t_end"] = res["t"][-1]
    res["phases"], res["mission_config"], res["target"] = ph, mcfg, target
    res["metrics"] = mission_metrics(res, desired, mcfg)
    return res


# ------------------------------------------------------------------ evaluation
def _runs(mask):
    """Contiguous True runs of a boolean array as (i0, i1) inclusive index pairs."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts, ends = np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]]
    return list(zip(starts, ends))


def _rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def mission_metrics(res: dict, desired: DesiredFeatures, mcfg: MissionConfig, settle: float = 4.0,
                    regain: float = 2.0, xy_tol: float = 0.10) -> dict:
    """Image-space and world-space metrics, separately, per phase (see module docstring)."""
    L, Fr, ph = res["log"], res["frames"], res["phases"]
    t = res["t"]
    mode = np.asarray(L["mode"]).astype(str)
    e_xy = np.linalg.norm(L["pos"][:, :2] - L["p_gt"][:, :2], axis=1)           # horizontal world error
    e_z = L["pos"][:, 2] - L["p_gt"][:, 2]
    e_yaw = wrap(L["eta"][:, 2] - L["psi_gt"])
    tgt_speed = np.linalg.norm(np.gradient(L["target"][:, :2], t, axis=0), axis=1) if len(t) > 2 else np.zeros(len(t))
    ft, fmode = Fr["t"], np.asarray(Fr["mode"]).astype(str)
    det, e_px_v = Fr["detected"], np.linalg.norm(np.nan_to_num(Fr["e_px_v"], nan=0.0), axis=1)
    out = dict(finite=bool(res["finite"]), aborted=bool(ph["aborted"]),
               t_takeoff_end_s=ph["t_takeoff_end"], t_acquired_s=ph["t_acquired"],
               acquisition_delay_s=float(ph["t_acquired"] - ph["t_takeoff_end"]),
               t_land_start_s=ph["t_land_start"], t_end_s=ph["t_end"])
    # which modes occurred
    out["modes_visited"] = [m_ for m_ in ("TAKEOFF", "ACQUIRE", "TRACKING", "COAST", "HOVER", "SEARCH", "LAND") if (mode == m_).any()]
    out["time_in_mode_s"] = {m_: float((mode == m_).sum() * res["config"].dt) for m_ in out["modes_visited"]}
    # target-loss runs: long (>= LONG_LOSS_S, e.g. occlusion) vs short (dropped frames, COAST only)
    loss_runs = _runs(np.isin(mode, LOSS_MODES))
    dtc = res["config"].dt
    long_runs = [(i0, i1) for i0, i1 in loss_runs if (i1 - i0 + 1) * dtc >= LONG_LOSS_S]
    # steady tracking: VISION phase, at least `settle` s after engagement and after each long loss
    vis_phase = np.isin(mode, ("TRACKING",) + LOSS_MODES)
    t_ref = np.full(len(t), ph["t_acquired"] if np.isfinite(ph["t_acquired"]) else np.inf)
    for i0, i1 in long_runs:
        t_ref[min(i1 + 1, len(t) - 1):] = t[min(i1 + 1, len(t) - 1)]
    steady = vis_phase & (t >= t_ref + settle) & ~np.isin(mode, ("HOVER", "SEARCH"))
    fvis = np.isin(fmode, ("TRACKING",) + LOSS_MODES)
    fsteady = fvis & (ft >= np.interp(ft, t, t_ref) + settle) & ~np.isin(fmode, ("HOVER", "SEARCH"))
    for name, sel_t, sel_f in (("static", steady & (tgt_speed < 0.02), fsteady & (np.interp(ft, t, tgt_speed) < 0.02)),
                               ("moving", steady & (tgt_speed >= 0.02), fsteady & (np.interp(ft, t, tgt_speed) >= 0.02))):
        d = sel_f & det
        out[f"{name}_track"] = dict(
            seconds=float(sel_t.sum() * res["config"].dt),
            # image space (detected frames, de-rotated image / features)
            image_rmse_px=_rms(e_px_v[d]), image_max_px=float(np.max(e_px_v[d])) if d.any() else float("nan"),
            feature_rmse_xy_norm=_rms(Fr["e"][d][:, :2]), feature_rmse_Z_m=_rms(Fr["e"][d][:, 2]),
            feature_rmse_alpha_deg=float(np.rad2deg(_rms(Fr["e"][d][:, 3][np.isfinite(Fr["e"][d][:, 3])]))) if d.any() else float("nan"),
            # world space (against ground truth)
            world_xy_rmse_m=_rms(e_xy[sel_t]), world_xy_max_m=float(np.max(e_xy[sel_t])) if sel_t.any() else float("nan"),
            world_z_rmse_m=_rms(e_z[sel_t]), world_yaw_rmse_deg=float(np.rad2deg(_rms(e_yaw[sel_t]))))
    # target-loss events inside VISION
    events = []
    for i0, i1 in long_runs:
        seg = mode[i0:i1 + 1]
        t0, t1 = float(t[i0]), float(t[min(i1 + 1, len(t) - 1)])
        after = np.flatnonzero((t >= t1) & (mode == "TRACKING"))
        t_back = float(t[after[0]]) if len(after) else float("nan")
        rec = np.flatnonzero((t >= t1) & (e_xy <= xy_tol))
        events.append(dict(t_start_s=t0, t_end_s=t1, duration_s=t1 - t0,
                           modes=[m_ for m_ in LOSS_MODES if (seg == m_).any()],
                           world_xy_error_at_loss_start_m=float(e_xy[i0]),
                           world_xy_error_max_during_m=float(np.max(e_xy[i0:i1 + 1])),
                           world_xy_error_at_reacquisition_m=float(e_xy[np.searchsorted(t, t_back)]) if np.isfinite(t_back) else float("nan"),
                           reacquired=bool(np.isfinite(t_back)), reacquisition_delay_s=t_back - t1 if np.isfinite(t_back) else float("nan"),
                           time_to_xy_within_tol_s=float(t[rec[0]] - t1) if len(rec) else float("nan")))
    out["loss_events"], out["xy_tolerance_m"] = events, xy_tol
    out["short_dropout_runs"] = len(loss_runs) - len(long_runs)
    # detection statistics
    vis = Fr["visible"]
    out["detection_rate_all_frames"] = float(det.mean())
    out["detection_rate_when_visible"] = float((det & vis).sum() / max(vis.sum(), 1))
    # landing
    if np.isfinite(ph["t_land_start"]):
        i_l = np.searchsorted(t, ph["t_land_start"])
        z, vz = L["pos"][:, 2], L["vel"][:, 2]
        g = np.flatnonzero((np.arange(len(t)) >= i_l) & (z <= 0.10))
        out["landing"] = dict(
            start_xy_error_to_target_m=float(e_xy[i_l]),
            touchdown_vz_mps=float(vz[g[0]]) if len(g) else float("nan"),
            max_descent_speed_mps=float(-np.min(vz[i_l:])), final_height_m=float(z[-1]),
            final_xy_error_to_target_m=float(e_xy[-1]), final_tilt_deg=float(np.rad2deg(np.max(np.abs(L["eta"][-1, :2])))))
    # actuators
    f = L["f"]
    f_min, f_max = 0.298, 12.0
    out["rotor_thrust_min_N"], out["rotor_thrust_max_N"] = float(np.nanmin(f)), float(np.nanmax(f))
    out["rotor_saturation_fraction"] = float(np.mean(np.any((f <= f_min + 1e-6) | (f >= f_max - 1e-6), axis=1)))
    out["max_tilt_deg"] = float(np.rad2deg(np.max(np.abs(L["eta"][:, :2]))))
    return out
