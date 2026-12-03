"""
Vision Experiment 6: end-to-end vision-based mission
(custom NumPy simulator, synthetic camera, OpenCV detector).

TAKEOFF (position-based) -> ACQUIRE -> IBVS tracking (static, then moving target) -> target loss
(COAST -> HOVER -> SEARCH) -> re-acquisition -> LAND (position-based, over the current position).

Scenarios (all seeded, same camera / detector / controller stack):
  static_clean        static target, no image noise, no dropout, no occlusion
  moving_line_noisy   target drives 0.4 m/s on a line (t = 10..26 s); pixel noise 4 grey levels, 10 % dropped
                      detections, 1 frame latency, occlusion window 14.0-17.5 s (> t_search -> SEARCH)
  moving_circle_noisy same on a circle of radius 2 m (0.4 m/s)
  moving_line_noisy_smc  same as moving_line_noisy with the Sliding Mode controller

Metrics are written separately for image space and world space (see hoverwise/vision/mission.py, mission_metrics).
Outputs (results/vision/exp6_mission/): mission_metrics.json, mission_metrics.md, timeseries_<scenario>.csv,
mission_<scenario>.png.
Run:  python experiments/vision/run_vision_exp6_mission.py
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hoverwise.control.controllers import CascadedPIDController, SlidingModeController
from hoverwise.dynamics import QuadcopterParams
from hoverwise.vision.mission import MissionConfig, circle_then_stop, line_then_stop, simulate_vision_mission
from hoverwise.vision.camera import ImageDegradation
from hoverwise.vision.simulation import VisionSimConfig
from hoverwise.vision.camera import static_target

OUT = os.path.join(ROOT, "results", "vision", "exp6_mission")
NOISY = dict(degradation=ImageDegradation(pixel_noise_std=4.0, occlusion_windows=((14.0, 17.5),)),
             cfg=dict(detection_dropout=0.10, latency_frames=1))
CLEAN = dict(degradation=None, cfg=dict())


def scenarios():
    return {
        "static_clean": dict(target=static_target((0.0, 0.0)), ctrl="pid", mcfg=MissionConfig(t_land_cmd=16.0), **CLEAN),
        "moving_line_noisy": dict(target=line_then_stop(), ctrl="pid", mcfg=MissionConfig(), **NOISY),
        "moving_circle_noisy": dict(target=circle_then_stop(), ctrl="pid", mcfg=MissionConfig(), **NOISY),
        "moving_line_noisy_smc": dict(target=line_then_stop(), ctrl="smc", mcfg=MissionConfig(), **NOISY),
    }


def run_scenario(name, sc, seed=1):
    ctrl = {"pid": CascadedPIDController, "smc": SlidingModeController}[sc["ctrl"]](QuadcopterParams())
    cfg = VisionSimConfig(t_end=sc["mcfg"].t_max, seed=seed, **sc["cfg"])
    return simulate_vision_mission(sc["target"], ctrl, sc["mcfg"], cfg, degradation=sc["degradation"])


INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
MODE_COL = {"TAKEOFF": "#c9c7c0", "ACQUIRE": "#9a9890", "TRACKING": "#2a78d6", "COAST": "#eb6834", "HOVER": "#b8860b",
            "SEARCH": "#7a4fb5", "LAND": "#3d8f5a"}


def _style(ax, title, ylabel):
    ax.set_facecolor(SURF); ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2); ax.set_xlabel("time (s)", fontsize=9, color=INK2)
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)


def plot(name, r):
    L, F, t = r["log"], r["frames"], r["t"]
    mode = np.asarray(L["mode"]).astype(str)
    fig, axs = plt.subplots(2, 3, figsize=(14, 7), facecolor=SURF)
    # mode band on every time axis
    def bands(ax):
        i = 0
        while i < len(t):
            j = i
            while j + 1 < len(t) and mode[j + 1] == mode[i]: j += 1
            ax.axvspan(t[i], t[min(j + 1, len(t) - 1)], color=MODE_COL[mode[i]], alpha=0.13, lw=0)
            i = j + 1
    ax = axs[0, 0]; _style(ax, "Top view", "y (m)"); ax.set_xlabel("x (m)", fontsize=9, color=INK2)
    ax.plot(L["target"][:, 0], L["target"][:, 1], color=INK2, ls=":", lw=1.2, label="target (ground truth)")
    ax.plot(L["pos"][:, 0], L["pos"][:, 1], color="#2a78d6", lw=1.3, label="vehicle"); ax.set_aspect("equal")
    ax.legend(fontsize=8, frameon=False, labelcolor=INK2)
    ax = axs[0, 1]; _style(ax, "Altitude", "z (m)"); bands(ax)
    ax.plot(t, L["pos"][:, 2], color="#2a78d6", lw=1.3, label="z"); ax.plot(t, L["pos_d"][:, 2], color=INK2, ls=":", lw=0.9, label="setpoint")
    ax.legend(fontsize=8, frameon=False, labelcolor=INK2)
    ax = axs[0, 2]; _style(ax, "IBVS mode / phase", ""); 
    names = list(MODE_COL); ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.step(t, [names.index(m) for m in mode], color=INK, lw=1.1, where="post")
    ax = axs[1, 0]; _style(ax, "Image-space error (virtual image, detected frames)", "|e_px| (px)"); bands(ax)
    ft = F["t"]; e = np.linalg.norm(F["e_px_v"], axis=1)
    ax.plot(ft, e, color="#2a78d6", lw=0.9)
    ax = axs[1, 1]; _style(ax, "World-space error (ground truth)", "error (m)"); bands(ax)
    ax.plot(t, np.linalg.norm(L["pos"][:, :2] - L["p_gt"][:, :2], axis=1), color="#2a78d6", lw=1.2, label="horizontal")
    ax.plot(t, np.abs(L["pos"][:, 2] - L["p_gt"][:, 2]), color="#eb6834", ls="--", lw=1.0, label="height |z - z_gt|")
    ax.set_ylim(0, 3); ax.legend(fontsize=8, frameon=False, labelcolor=INK2)
    ax = axs[1, 2]; _style(ax, "Rotor thrusts (max / min)", "f_i (N)"); bands(ax)
    ax.plot(t, L["f"].max(axis=1), color="#2a78d6", lw=1.0); ax.plot(t, L["f"].min(axis=1), color="#2a78d6", ls="--", lw=1.0)
    fig.suptitle(f"Vision mission - {name} ({r['controller']})", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); p = os.path.join(OUT, f"mission_{name}.png"); fig.savefig(p, dpi=120, facecolor=SURF); plt.close(fig)


def save_csv(name, r):
    L, t = r["log"], r["t"]
    cols = ["t", "mode"] + [f"pos_{a}" for a in "xyz"] + [f"pos_d_{a}" for a in "xyz"] + [f"gt_{a}" for a in "xyz"] \
           + ["roll", "pitch", "yaw", "yaw_gt"] + [f"f{i}" for i in range(1, 5)]
    with open(os.path.join(OUT, f"timeseries_{name}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(cols)
        for i in range(0, len(t), 2):
            w.writerow([f"{t[i]:.3f}", L["mode"][i]] + [f"{v:.6g}" for v in np.concatenate(
                [L["pos"][i], L["pos_d"][i], L["p_gt"][i], L["eta"][i], [L["psi_gt"][i]], L["f"][i]])])


def main():
    os.makedirs(OUT, exist_ok=True)
    res, md = {}, ["# Vision experiment 6 - end-to-end mission (NumPy simulator)\n"]
    for name, sc in scenarios().items():
        r = run_scenario(name, sc)
        plot(name, r); save_csv(name, r)
        m = r["metrics"]
        res[name] = dict(controller=r["controller"], seed=1, metrics=m)
        print(f"[{name}] finite={m['finite']} modes={m['modes_visited']} acq={m['acquisition_delay_s']:.2f}s "
              f"moving xy RMSE={m['moving_track']['world_xy_rmse_m']:.3f} m final h={m.get('landing',{}).get('final_height_m')}")
    with open(os.path.join(OUT, "mission_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
    f = lambda v, n=3: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{n}f}"
    names = list(res)
    md += ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    rows = [("Acquisition delay after take-off (s)", lambda m: f(m["acquisition_delay_s"], 2)),
            ("Static tracking: image RMSE (px)", lambda m: f(m["static_track"]["image_rmse_px"], 1)),
            ("Static tracking: world xy RMSE (m)", lambda m: f(m["static_track"]["world_xy_rmse_m"])),
            ("Moving tracking: image RMSE (px)", lambda m: f(m["moving_track"]["image_rmse_px"], 1)),
            ("Moving tracking: world xy RMSE (m)", lambda m: f(m["moving_track"]["world_xy_rmse_m"])),
            ("Moving tracking: world xy max (m)", lambda m: f(m["moving_track"]["world_xy_max_m"])),
            ("Height RMSE while tracking (m)", lambda m: f(m["moving_track"]["world_z_rmse_m"] if m["moving_track"]["seconds"] else m["static_track"]["world_z_rmse_m"], 4)),
            ("Long target-loss events", lambda m: str(len(m["loss_events"]))),
            ("Loss duration (s)", lambda m: ", ".join(f(e["duration_s"], 2) for e in m["loss_events"]) or "-"),
            ("Modes during loss", lambda m: "; ".join("/".join(e["modes"]) for e in m["loss_events"]) or "-"),
            ("Max world xy error during loss (m)", lambda m: ", ".join(f(e["world_xy_error_max_during_m"], 2) for e in m["loss_events"]) or "-"),
            ("Time to xy < 0.10 m after re-acquisition (s)", lambda m: ", ".join(f(e["time_to_xy_within_tol_s"], 2) for e in m["loss_events"]) or "-"),
            ("Short dropout runs (COAST only)", lambda m: str(m["short_dropout_runs"])),
            ("Detection rate, target visible", lambda m: f(m["detection_rate_when_visible"], 2)),
            ("Landing: vz at 0.10 m (m/s)", lambda m: f(m["landing"]["touchdown_vz_mps"], 2)),
            ("Landing: final height (m)", lambda m: f(m["landing"]["final_height_m"])),
            ("Landing: final xy distance to target (m)", lambda m: f(m["landing"]["final_xy_error_to_target_m"])),
            ("Rotor saturation fraction", lambda m: f(m["rotor_saturation_fraction"], 3)),
            ("Max tilt (deg)", lambda m: f(m["max_tilt_deg"], 1))]
    for lab, fn in rows:
        md.append(f"| {lab} | " + " | ".join(fn(res[n]["metrics"]) for n in names) + " |")
    md.append("\nLanding is position-based over the vehicle's current horizontal position (not a visual landing). "
              "Static/moving tracking windows start 4 s after engagement or re-acquisition.")
    open(os.path.join(OUT, "mission_metrics.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    return res


if __name__ == "__main__":
    main()
