"""
Hover validation (custom NumPy simulator).

Take off -> stationary hover -> small disturbance -> recovery -> landing, for the Cascaded PID and the
Sliding Mode controller, in six conditions (same seed, same reference, same sensor-noise sequence):

  baseline_ideal   noise-free, baseline rigid-body model only (ground effect, motor lag, rotor gyro OFF)
  ideal            noise-free, full simulator model (ground effect, motor lag, rotor gyro ON)
  noisy            controller sees sensor noise (sigma_p 1 cm, sigma_v 2 cm/s, sigma_eta 0.3 deg, sigma_w 0.01 rad/s)
  force_1N         noisy + 1 N world-frame force pulse (+x) for 0.5 s   (~10 % of the weight)
  force_3N         noisy + 3 N world-frame force pulse (+x) for 0.5 s   (~29 % of the weight)
  torque           noisy + body torque pulse (0.02, -0.02, 0.01) N m for 0.3 s

Outputs (results/hover/): hover_metrics.json, hover_metrics.md, timeseries_<case>_<ctrl>.csv (force_1N, ideal),
hover_<case>.png.
Run:  python experiments/run_hover_validation.py
"""
import csv
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hoverwise.dynamics import QuadcopterParams
from hoverwise.simulation.hover import HoverConfig, run_hover

OUT = os.path.join(ROOT, "results", "hover")
CASES = {
    "baseline_ideal": (HoverConfig(noise=None), QuadcopterParams(enable_ground_effect=False, enable_motor_lag=False,
                                                                 enable_rotor_gyro=False)),
    "ideal": (HoverConfig(noise=None), None),
    "noisy": (HoverConfig(), None),
    "force_1N": (HoverConfig(force_pulse=(1.0, 0.0, 0.0), pulse_duration=0.5), None),
    "force_3N": (HoverConfig(force_pulse=(3.0, 0.0, 0.0), pulse_duration=0.5), None),
    "torque": (HoverConfig(torque_pulse=(0.02, -0.02, 0.01), pulse_duration=0.3), None),
}
NAMES = {"pid": "Cascaded PID", "smc": "Sliding Mode"}
# colour-blind-safe pair for PID / SMC, plus neutral ink and surface colours
C = {"pid": "#2a78d6", "smc": "#eb6834"}
LS = {"pid": "-", "smc": "--"}                 # second, non-colour identity channel
INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"

TABLE = [
    ("hover_pos_rmse_m", "Hover position RMSE (m)", 4), ("hover_pos_max_m", "Hover max position error (m)", 4),
    ("hover_vel_rmse_mps", "Hover speed RMSE (m/s)", 4), ("hover_vel_max_mps", "Hover max speed (m/s)", 4),
    ("hover_roll_max_deg", "Hover max |roll| (deg)", 3), ("hover_pitch_max_deg", "Hover max |pitch| (deg)", 3),
    ("hover_yaw_err_max_deg", "Hover max |yaw error| (deg)", 3),
    ("hover_thrust_ratio_mean", "Mean T / (m g)", 4), ("hover_thrust_dev_max_N", "Max |T - m g| (N)", 3),
    ("hover_rotor_thrust_mean_over_mg4", "Mean rotor thrust / (m g / 4)", 4),
    ("rotor_saturation_fraction_hover", "Rotor at a limit, hover (fraction)", 3),
    ("rotor_saturation_fraction_flight", "Rotor at a limit, whole flight (fraction)", 3),
    ("disturbance_max_deviation_m", "Max deviation after disturbance (m)", 4),
    ("settle_time_5cm_s", "Settling time to 5 cm (s)", 2), ("settle_time_2cm_s", "Settling time to 2 cm (s)", 2),
    ("takeoff_overshoot_m", "Take-off overshoot (m)", 4), ("takeoff_settle_time_s", "Take-off settling to 5 cm (s)", 2),
    ("landing_touchdown_vz_mps", "Vertical speed at 0.10 m (m/s)", 4), ("final_height_m", "Final height (m)", 3),
    ("final_xy_error_m", "Final horizontal error (m)", 4),
]


def _fmt(v, nd):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    return f"{v:.{nd}f}"


def _style(ax, title, ylabel):
    ax.set_facecolor(SURF)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def plot_case(case, runs):
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), facecolor=SURF)
    tl = next(iter(runs.values()))["timeline"]
    for ax in axs.ravel():
        ax.axvspan(tl["t_dist_on"], tl["t_dist_off"], color="#9a9890", alpha=0.25, lw=0)
        ax.set_xlabel("time (s)", fontsize=9, color=INK2)
    spec = [("Altitude", "z (m)"), ("Horizontal position error", "x, y error (m)"), ("Speed", "|v| (m/s)"),
            ("Roll and pitch", "angle (deg)"), ("Collective thrust", "T / (m g)"), ("Rotor thrusts", "f_i (N)")]
    for ax, (ti, yl) in zip(axs.ravel(), spec):
        _style(ax, ti, yl)
    for k, s in runs.items():
        t, kw = s["t"], dict(color=C[k], ls=LS[k], lw=1.3, label=NAMES[k])
        axs[0, 0].plot(t, s["pos"][:, 2], **kw)
        axs[0, 1].plot(t, s["pos"][:, 0] - s["pos_des"][:, 0], **kw)
        axs[0, 1].plot(t, s["pos"][:, 1] - s["pos_des"][:, 1], color=C[k], ls=LS[k], lw=0.7, alpha=0.6)
        axs[0, 2].plot(t, np.linalg.norm(s["vel"], axis=1), **kw)
        axs[1, 0].plot(t, np.rad2deg(s["eta"][:, 0]), **kw)
        axs[1, 0].plot(t, np.rad2deg(s["eta"][:, 1]), color=C[k], ls=LS[k], lw=0.7, alpha=0.6)
        m, g = 1.05, 9.81
        axs[1, 1].plot(t, s["u_virtual"][:, 0] / (m * g), **kw)
        axs[1, 2].plot(t, s["rotor_thrust_cmd"].max(axis=1), **kw)
        axs[1, 2].plot(t, s["rotor_thrust_cmd"].min(axis=1), color=C[k], ls=LS[k], lw=0.7, alpha=0.6)
    first = next(iter(runs.values()))
    axs[0, 0].plot(first["t"], first["pos_des"][:, 2], color=INK2, lw=0.9, ls=":", label="reference")
    axs[1, 1].axhline(1.0, color=INK2, lw=0.9, ls=":")
    axs[1, 2].axhline(1.05 * 9.81 / 4, color=INK2, lw=0.9, ls=":")
    axs[0, 1].text(0.02, 0.95, "thick: x, thin: y", transform=axs[0, 1].transAxes, fontsize=8, color=INK2, va="top")
    axs[1, 0].text(0.02, 0.95, "thick: roll, thin: pitch", transform=axs[1, 0].transAxes, fontsize=8, color=INK2, va="top")
    axs[1, 2].text(0.02, 0.95, "thick: max rotor, thin: min rotor; dotted: m g / 4", transform=axs[1, 2].transAxes,
                   fontsize=8, color=INK2, va="top")
    axs[0, 0].legend(fontsize=8, frameon=False, labelcolor=INK2, loc="center right")
    fig.suptitle(f"Hover validation - {case} (grey band: disturbance window)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    path = os.path.join(OUT, f"hover_{case}.png")
    fig.savefig(path, dpi=130, facecolor=SURF)
    plt.close(fig)
    return path


def save_csv(case, k, s):
    path = os.path.join(OUT, f"timeseries_{case}_{k}.csv")
    cols = (["t"] + [f"pos_{a}" for a in "xyz"] + [f"pos_des_{a}" for a in "xyz"] + [f"vel_{a}" for a in "xyz"]
            + ["roll", "pitch", "yaw"] + ["T", "tau_x", "tau_y", "tau_z"] + [f"f{i}" for i in range(1, 5)]
            + [f"w{i}" for i in range(1, 5)])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(0, len(s["t"]), 2):                                  # 50 Hz
            w.writerow([f"{v:.6g}" for v in np.concatenate([[s["t"][i]], s["pos"][i], s["pos_des"][i], s["vel"][i],
                                                            s["eta"][i], s["u_virtual"][i], s["rotor_thrust_cmd"][i],
                                                            s["rotor_speeds"][i]])])
    return path


def run_hover_validation():
    os.makedirs(OUT, exist_ok=True)
    results, md = {}, ["# Hover validation (custom NumPy simulator)\n"]
    for case, (cfg, params) in CASES.items():
        runs = {k: run_hover(k, cfg, params) for k in ("pid", "smc")}
        results[case] = {NAMES[k]: s["metrics"] for k, s in runs.items()}
        results[case]["_config"] = dict(
            z_hover=cfg.z_hover, noise=cfg.noise, seed=cfg.seed, dt=cfg.dt, force_pulse_N=list(cfg.force_pulse),
            torque_pulse_Nm=list(cfg.torque_pulse), pulse_duration_s=cfg.pulse_duration,
            ground_effect=(params.enable_ground_effect if params else True),
            motor_lag=(params.enable_motor_lag if params else True),
            rotor_gyro=(params.enable_rotor_gyro if params else True),
            timeline=next(iter(runs.values()))["timeline"])
        if case in ("force_1N", "force_3N", "ideal"):
            plot_case(case, runs)
        if case in ("force_1N", "ideal"):
            for k, s in runs.items():
                save_csv(case, k, s)
        names = [NAMES["pid"], NAMES["smc"]]
        rows = [(key, lab, nd) for key, lab, nd in TABLE if key in results[case][names[0]]]
        md += [f"\n## {case}\n", "| Metric | " + " | ".join(names) + " |", "|---|---|---|"]
        for key, lab, nd in rows:
            md.append(f"| {lab} | " + " | ".join(_fmt(results[case][n].get(key), nd) for n in names) + " |")
        print(f"[{case}] " + "  ".join(f"{NAMES[k]}: RMSE {s['metrics']['hover_pos_rmse_m']:.4f} m, finite={s['metrics']['finite']}"
                                         for k, s in runs.items()))
    with open(os.path.join(OUT, "hover_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
    with open(os.path.join(OUT, "hover_metrics.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    return results


if __name__ == "__main__":
    run_hover_validation()
    print(f"results in {OUT}")
