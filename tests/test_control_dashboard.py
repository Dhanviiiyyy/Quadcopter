"""Manual-control chain without Tk or MuJoCo: reference generator + controller + MuJoCo stand-in
(TEST DOUBLE, not MuJoCo).  The Tkinter window itself is not tested."""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from hoverwise.manual.pilot import ManualCommand, ManualReferenceGenerator, format_telemetry, state_dict


def _setup():
    from hoverwise.mujoco_env import mujoco_standin
    from hoverwise.control.controllers import CascadedPIDController
    from hoverwise.dynamics import QuadcopterParams
    from hoverwise.mujoco_env.mujoco_sim import MuJoCoQuadcopterSim
    P = QuadcopterParams(enable_ground_effect=False, enable_rotor_gyro=False)
    sim = MuJoCoQuadcopterSim(engine=mujoco_standin, params=P)
    sim.reset(initial_pos=[0, 0, 0.202], initial_thrust=sim.allocator.f_min)
    ctrl = CascadedPIDController(P, allocator=sim.allocator)
    return sim, ctrl, ManualReferenceGenerator(sim.get_state()[0:3])


def _fly(sim, ctrl, gen, cmd, seconds):
    t = 0.0
    for _ in range(int(seconds / sim.dt)):
        p, v, a, psi = gen.update(cmd, sim.dt)
        u, _ = ctrl.compute_control(t, sim.dt, sim.get_state(), p, v, a, psi)
        sim.step(u)
        t += sim.dt
    return sim.get_state()


def test_reference_integrates_velocity_in_heading_frame():
    g = ManualReferenceGenerator([0, 0, 1.0], yaw=np.pi / 2)
    cmd = ManualCommand(armed=True, vx=1.0, yaw_deg=90.0)
    for _ in range(300):
        p, v, a, psi = g.update(cmd, 0.01)
    assert abs(p[0]) < 0.1 and p[1] > 1.5 and abs(v[1] - 1.0) < 0.05     # heading +y -> forward moves +y


def test_tilt_command_gives_forward_acceleration_and_decays():
    g = ManualReferenceGenerator([0, 0, 1.0])
    cmd = ManualCommand(armed=True, pitch_deg=10.0)
    for _ in range(100):
        p, v, a, psi = g.update(cmd, 0.01)
    assert v[0] > 1.0 and abs(v[1]) < 1e-9
    cmd.pitch_deg = 0.0
    for _ in range(500):
        p, v, a, psi = g.update(cmd, 0.01)
    assert abs(v[0]) < 0.05


def test_reference_never_goes_below_floor():
    g = ManualReferenceGenerator([0, 0, 0.3])
    cmd = ManualCommand(armed=True, vz=-1.0)
    for _ in range(500):
        p, *_ = g.update(cmd, 0.01)
    assert p[2] >= 0.1 - 1e-12


def test_takeoff_climb_hold_and_move_in_closed_loop():
    sim, ctrl, gen = _setup()
    cmd = ManualCommand(armed=True, vz=0.45)
    _fly(sim, ctrl, gen, cmd, 2.0)                    # the dashboard's 2 s climb
    cmd.vz = 0.0
    x = _fly(sim, ctrl, gen, cmd, 4.0)
    assert abs(x[2] - (0.202 + 0.9)) < 0.08 and np.all(np.isfinite(x))
    cmd.vx = 0.5
    x = _fly(sim, ctrl, gen, cmd, 4.0)
    assert x[0] > 1.5 and abs(x[1]) < 0.15


def test_telemetry_format():
    d = state_dict(np.zeros(12), 1.5, [1, 2, 3, 4])
    txt = format_telemetry(d)
    assert "time" in txt and "total 10.00 N" in txt
