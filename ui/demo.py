"""
Back end of the IBVS vs PBVS demo (ui/static/index.html, served by ui/app.py).

The demo is Vision Experiment 5 (experiments/vision/run_vision_exp5_position_vs_vision.py) run live:
same moving target (line, 0.5 m/s, starts at t = 1 s), same start above the target, same seed, same
cascaded PID controller and the same 0.6 m horizontal GPS bias. The scenario constants are imported
from that experiment, so the UI and the reported results use identical settings.

    IBVS -> hoverwise.vision.simulation.simulate_vision_tracking
            (camera -> detector -> image features -> PI-IBVS)
    PBVS -> hoverwise.vision.simulation.simulate_position_tracking
            (position-based baseline: the controller is given the target position and uses its own
            GPS position; the camera image is recorded for display only)

This module only runs the simulations, draws the detector output onto the rendered images and packs
the logs for playback. Options: GPS bias on/off (on = the Exp 5 "GPS bias" variants, including 0.3 m
noise on the target position given to PBVS) and a 3 s occlusion (10-13 s) that exercises the IBVS
target-loss logic (COAST -> HOVER -> SEARCH -> re-acquire).
"""
import os
import sys
import threading
import uuid

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "vision"))

from hoverwise.control.controllers import CascadedPIDController
from hoverwise.dynamics import QuadcopterParams
from hoverwise.vision.detection import ColorTargetDetector
from hoverwise.vision.camera import ImageDegradation
from hoverwise.vision.simulation import VisionSimConfig, simulate_position_tracking, simulate_vision_tracking
import run_vision_exp5_position_vs_vision as exp5  # noqa: E402

T_END = 20.0
FRAME_DT = 0.08                     # stored camera frames for playback (every 2nd camera frame, 12.5 Hz)
SCALE = 2                           # displayed image = 2 x (320 x 240)
OCCLUSION = (10.0, 13.0)            # s, only when the occlusion switch is on
PBVS_TARGET_NOISE = 0.3             # m, Exp 5 "Position-based (GPS bias)" variant
MODES = ("ibvs", "pbvs")
TARGET_STATUS = {"TRACKING": "TRACKING", "COAST": "LOST", "HOVER": "LOST", "SEARCH": "SEARCHING"}

_CACHE, _LOCK = {}, threading.Lock()
BOOT = uuid.uuid4().hex[:8]          # changes on every server start; used to bust browser image caches
_KEY_LOCKS = {}


def key_of(mode, bias, occlusion):
    return f"{mode}-{'bias' if bias else 'nobias'}-{'occ' if occlusion else 'clear'}"


def _scenario():
    tg, x0 = exp5.targets()["line_0.5mps"]
    return tg, x0


def _simulate(mode, bias, occlusion):
    tg, x0 = _scenario()
    b = exp5.BIAS if bias else np.zeros(3)
    rec = tuple(np.round(np.arange(0.0, T_END + 1e-9, FRAME_DT), 3))
    cfg = VisionSimConfig(t_end=T_END, seed=exp5.SEED, position_bias=b, record_frames=rec)
    deg = ImageDegradation(occlusion_windows=(OCCLUSION,) if occlusion else ())
    ctrl = CascadedPIDController(QuadcopterParams())
    if mode == "ibvs":
        r = simulate_vision_tracking(tg, ctrl, x0, cfg, degradation=deg)
    else:
        r = simulate_position_tracking(tg, ctrl, x0, cfg, target_info_noise=PBVS_TARGET_NOISE if bias else 0.0,
                                       degradation=deg)
    return r, b


# ----------------------------------------------------------------------------------------- drawing
def _put(img, text, org, scale=0.55, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _band(img, y0, y1):
    roi = img[y0:y1]
    img[y0:y1] = (0.45 * roi).astype(np.uint8)


def _draw(fr, mode, status, e_px, t):
    """Real rendered image + real detector output. IBVS: the detection the controller used (obs);
    PBVS: the detector is re-run on the same image for display only (PBVS does not use it)."""
    img = cv2.resize(fr["image"], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
    S = SCALE
    us, vs = fr["uv_star"]
    obs = fr["obs"] if fr["obs"] is not None else ColorTargetDetector().detect(fr["image"])
    ds = (int(round(us * S)), int(round(vs * S)))
    cv2.drawMarker(img, ds, (80, 255, 80), cv2.MARKER_CROSS, 34, 2, cv2.LINE_AA)            # desired image point
    cv2.circle(img, ds, 6, (80, 255, 80), 1, cv2.LINE_AA)
    if obs.main.found:
        c = (int(round(obs.main.u * S)), int(round(obs.main.v * S)))
        x, y, bw, bh = obs.main.bbox
        rad = int(round(0.5 * max(bw, bh) * S)) + 3
        cv2.circle(img, c, rad, (0, 255, 255), 2, cv2.LINE_AA)                              # bounding circle
        cv2.circle(img, c, 4, (0, 255, 255), -1, cv2.LINE_AA)                               # centroid
        cv2.arrowedLine(img, c, ds, (255, 255, 255), 1, cv2.LINE_AA, tipLength=0.08)        # image error
    if obs.marker.found:
        cv2.circle(img, (int(round(obs.marker.u * S)), int(round(obs.marker.v * S))), 3, (255, 200, 0), -1, cv2.LINE_AA)
    h, w = img.shape[:2]
    _band(img, 0, 34)
    _band(img, h - 30, h)
    _put(img, "IBVS" if mode == "ibvs" else "PBVS", (10, 24), 0.65, (120, 230, 255))
    _put(img, status, (80, 24), 0.6)
    _put(img, f"t = {t:5.2f} s", (w - 120, 24), 0.5, (220, 220, 220))
    if e_px is not None:
        _put(img, f"image error {e_px:.1f} px", (10, h - 10), 0.55)
    if mode == "pbvs":
        _put(img, "camera NOT used by PBVS (display only)", (w - 330, h - 10), 0.45, (200, 200, 200))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else b""


# --------------------------------------------------------------------------------------- packing
def _build(mode, bias, occlusion):
    r, b = _simulate(mode, bias, occlusion)
    L, F, t = r["log"], r["frames"], r["t"]
    # horizontal position error to the point that centres the target at Z* (ground truth, never seen by the vehicle)
    err_true = np.linalg.norm((L["pos"] - L["p_gt"])[:, :2], axis=1)
    times = sorted(r["images"])
    jpgs, frames = [], []
    for tk in times:
        k = int(np.argmin(np.abs(F["t"] - tk)))           # camera frame of this image
        kt = int(np.argmin(np.abs(t - tk)))               # simulation step of this image
        detected = bool(F["detected"][k])
        e_px = float(np.linalg.norm(F["e_px_v"][k])) if detected else None
        raw = str(F["mode"][k])
        if mode == "ibvs":
            status = TARGET_STATUS.get(raw, raw)
        else:
            status = "IN VIEW" if detected else "OUT OF VIEW"     # PBVS does not use the camera
        jpgs.append(_draw(r["images"][tk], mode, status if raw in ("TRACKING", "POSITION") else f"{status} ({raw})", e_px, tk))
        frames.append(dict(t=round(float(tk), 3), status=status, raw_mode=raw, detected=detected,
                           e_px=None if e_px is None else round(e_px, 2),
                           err_true=round(float(err_true[kt]), 4),
                           pos=np.round(L["pos"][kt], 3).tolist(), pos_d=np.round(L["pos_d"][kt], 3).tolist(),
                           target=np.round(L["target"][kt], 3).tolist()))
    sel = t >= exp5.T_EVAL
    summary = dict(horiz_rmse_eval=float(np.sqrt(np.mean(err_true[sel] ** 2))), horiz_max_eval=float(err_true[sel].max()),
                   eval_from_s=exp5.T_EVAL, finite=bool(r["finite"]))
    s = slice(None, None, 4)
    series = dict(t=np.round(t[s], 2).tolist(), err_true=np.round(err_true[s], 4).tolist())
    return dict(key=key_of(mode, bias, occlusion), boot=BOOT, mode=mode, bias=bool(bias), occlusion=bool(occlusion),
                bias_m=float(np.linalg.norm(b)), frames=frames, series=series, summary=summary), jpgs


def get(mode, bias=True, occlusion=False):
    """Returns the packed run (computing it once; later calls are served from memory)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    k = key_of(mode, bool(bias), bool(occlusion))
    with _LOCK:
        lk = _KEY_LOCKS.setdefault(k, threading.Lock())
    with lk:
        if k not in _CACHE:
            _CACHE[k] = _build(mode, bool(bias), bool(occlusion))
    return _CACHE[k][0]


def frame(key, i):
    run = _CACHE.get(key)
    if run is None or not (0 <= i < len(run[1])):
        return None
    return run[1][i]


def cached():
    return {k: v[0]["summary"] for k, v in _CACHE.items()}


def prewarm():
    """Computes the default comparison (GPS bias on, no occlusion) in the background at start-up."""
    def work():
        for m in MODES:
            try:
                get(m, True, False)
            except Exception as e:  # pragma: no cover - start-up convenience only
                print("prewarm failed:", e)
    threading.Thread(target=work, daemon=True).start()
