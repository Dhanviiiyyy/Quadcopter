"""Hover validation: ideal equilibrium, disturbance recovery and actuator feasibility.

Thresholds are set with margin above the values measured by experiments/run_hover_validation.py
(results/hover/hover_metrics.json); they are regression guards, not performance claims.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from hoverwise.allocation import RotorAllocator
from hoverwise.control.controllers import CascadedPIDController, SlidingModeController
from hoverwise.dynamics import QuadcopterDynamics, QuadcopterParams
from hoverwise.simulation.hover import HoverConfig, run_hover

BASELINE = dict(enable_ground_effect=False, enable_motor_lag=False, enable_rotor_gyro=False)
KINDS = ("pid", "smc")


# ----------------------------------------------------------------- ideal equilibrium
def test_hover_state_is_an_equilibrium_of_the_dynamics():
    """p = p_d, v = 0, phi = theta = 0, omega = 0, u = [m g, 0, 0, 0]  =>  x_dot = 0 (above the ground-effect height)."""
    P = QuadcopterParams()
    dyn = QuadcopterDynamics(P)
    x = np.zeros(12)
    x[2] = 2.0
    xdot = dyn.state_derivatives(0.0, x, np.array([P.mass * P.gravity, 0.0, 0.0, 0.0]))
    assert np.allclose(xdot, 0.0, atol=1e-12)
    # and the same equilibrium for any yaw
    x[8] = 1.1
    assert np.allclose(dyn.state_derivatives(0.0, x, np.array([P.mass * P.gravity, 0, 0, 0])), 0.0, atol=1e-12)


@pytest.mark.parametrize("ctrl_cls", [CascadedPIDController, SlidingModeController])
def test_controller_outputs_ideal_hover_command_at_equilibrium(ctrl_cls):
    """Zero error  =>  T = m g, tau = 0, f_i = m g / 4 (symmetric X configuration)."""
    P = QuadcopterParams()
    c = ctrl_cls(P)
    x = np.zeros(12)
    x[0:3] = [1.0, -2.0, 2.0]
    u, diag = c.compute_control(0.0, 0.01, x, x[0:3].copy(), np.zeros(3), np.zeros(3), 0.0)
    assert np.isclose(u[0], P.mass * P.gravity, rtol=1e-9)
    assert np.allclose(u[1:], 0.0, atol=1e-9)
    assert np.allclose(diag["f"], P.mass * P.gravity / 4.0, rtol=1e-9)
    w_i = np.sqrt(diag["f"] / P.k_thrust)
    assert np.allclose(w_i, np.sqrt(P.mass * P.gravity / (4 * P.k_thrust)))


# ------------------------------------------------------------------------- runs
@pytest.fixture(scope="module")
def runs():
    cfgs = {
        "baseline": (HoverConfig(noise=None), QuadcopterParams(**BASELINE)),
        "noisy": (HoverConfig(), None),
        "force": (HoverConfig(force_pulse=(1.0, 0.0, 0.0), pulse_duration=0.5), None),
        "torque": (HoverConfig(torque_pulse=(0.02, -0.02, 0.01), pulse_duration=0.3), None),
    }
    return {(n, k): run_hover(k, c, p) for n, (c, p) in cfgs.items() for k in KINDS}


@pytest.mark.parametrize("kind", KINDS)
def test_baseline_model_hovers_exactly(runs, kind):
    m = runs[("baseline", kind)]["metrics"]
    assert m["finite"]
    assert m["hover_pos_max_m"] < 1e-3 and m["hover_vel_max_mps"] < 1e-2
    assert m["hover_roll_max_deg"] < 1e-3 and m["hover_pitch_max_deg"] < 1e-3 and m["hover_yaw_err_max_deg"] < 1e-3
    assert abs(m["hover_thrust_ratio_mean"] - 1.0) < 1e-3
    assert abs(m["hover_rotor_thrust_mean_over_mg4"] - 1.0) < 1e-3
    assert m["hover_thrust_dev_max_N"] < 0.01


@pytest.mark.parametrize("kind", KINDS)
def test_noisy_hover_is_stationary_and_level(runs, kind):
    m = runs[("noisy", kind)]["metrics"]
    assert m["finite"]
    assert m["hover_pos_rmse_m"] < 0.01 and m["hover_pos_max_m"] < 0.02
    assert m["hover_vel_max_mps"] < 0.1
    assert m["hover_roll_max_deg"] < 4.0 and m["hover_pitch_max_deg"] < 4.0 and m["hover_yaw_err_max_deg"] < 1.0
    assert abs(m["hover_thrust_ratio_mean"] - 1.0) < 0.01
    assert abs(m["hover_rotor_thrust_mean_over_mg4"] - 1.0) < 0.01
    assert m["takeoff_overshoot_m"] < 0.02 and m["takeoff_settle_time_s"] < 4.0


@pytest.mark.parametrize("kind", KINDS)
def test_force_disturbance_recovery(runs, kind):
    m = runs[("force", kind)]["metrics"]
    assert m["finite"]
    assert 0.0 < m["disturbance_max_deviation_m"] < 0.10          # measured 0.049 (PID) / 0.058 (SMC)
    assert m["settle_time_2cm_s"] < 1.0                           # measured 0.31 / 0.32 s after the pulse ends
    assert m["final_hover_error_m"] < 0.01
    assert m["disturbance_max_tilt_deg"] < 30.0 + 1e-6            # tilt limit of the controllers


@pytest.mark.parametrize("kind", KINDS)
def test_torque_disturbance_recovery(runs, kind):
    m = runs[("torque", kind)]["metrics"]
    assert m["finite"] and m["disturbance_max_deviation_m"] < 0.03 and m["settle_time_2cm_s"] < 1.0


@pytest.mark.parametrize("name", ["baseline", "noisy", "force", "torque"])
@pytest.mark.parametrize("kind", KINDS)
def test_actuator_feasibility(runs, name, kind):
    """Every commanded rotor thrust stays inside [f_min, f_max]; no rotor limit is hit while hovering;
    the actual (motor-lag) rotor speed never exceeds the speed limit."""
    s = runs[(name, kind)]
    P = QuadcopterParams()
    A = RotorAllocator(P)
    f = s["rotor_thrust_cmd"]
    assert np.all(f >= A.f_min - 1e-9) and np.all(f <= A.f_max + 1e-9)
    assert s["rotor_speeds"].max() <= P.max_rotor_speed + 1e-6 and s["rotor_speeds"].min() >= P.min_rotor_speed - 1e-6
    m = s["metrics"]
    assert m["rotor_saturation_fraction_hover"] == 0.0
    assert m["rotor_saturation_fraction_airborne"] == 0.0
    assert m["rotor_thrust_max_N"] < 0.5 * A.f_max                 # large margin to the 12 N limit in hover tests
    assert np.all(np.isfinite(s["pos"])) and np.all(np.isfinite(s["eta"]))


@pytest.mark.parametrize("kind", KINDS)
def test_landing_is_gentle_and_on_the_pad(runs, kind):
    m = runs[("noisy", kind)]["metrics"]
    assert abs(m["landing_touchdown_vz_mps"]) < 0.4              # measured about 0.19 m/s at 0.10 m height
    assert m["landing_max_descent_speed_mps"] < 1.0
    assert m["final_height_m"] < 0.10 and m["final_xy_error_m"] < 0.02 and m["final_tilt_deg"] < 5.0


def test_hover_run_is_deterministic(runs):
    again = run_hover("pid", HoverConfig(force_pulse=(1.0, 0.0, 0.0), pulse_duration=0.5))
    assert again["metrics"] == runs[("force", "pid")]["metrics"]
