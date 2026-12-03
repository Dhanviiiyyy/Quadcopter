"""Planned flight (A* -> min-snap -> controller -> allocation -> MuJoCo).

The first three tests use the stand-in engine (a test double, NOT MuJoCo) and check the integration:
planning, trajectory, scene generation and the closed loop. The last two need MuJoCo and are skipped
without it: they fly the whole mission in MuJoCo and check the body-fixed camera of the generated scene
against the IBVS camera model.
"""
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from hoverwise.mujoco_env import planned_flight as R  # noqa: E402


def test_scene_xml_contains_obstacles_camera_and_parses():
    from hoverwise.mujoco_env import mujoco_standin
    with tempfile.TemporaryDirectory() as d:
        p = R.write_scene(os.path.join(d, "scene.xml"))
        xml = open(p, encoding="utf-8").read()
        assert xml.count('name="added_pillar_') == len(R.added_pillars())
        assert xml.count("</worldbody>") == 1
        assert xml.count('name="body_down"') == 1
        mujoco_standin.MjModel.from_xml_path(p)


def test_planned_mission_is_clear_and_feasible():
    env = R.build_environment()
    m, sched, rep = R.build_planned_mission(env)
    assert rep["out"]["ok"] and rep["back"]["ok"]
    assert rep["out"]["clearance"]["min_clearance_m"] >= R.REQUIRED_CLEARANCE
    assert rep["back"]["clearance"]["min_clearance_m"] >= R.REQUIRED_CLEARANCE
    assert sched["end"] > sched["touchdown"] > sched["land_t0"] > sched["track_t1"] > sched["goal_hover_t1"]
    assert np.allclose(m.evaluate(0.0).pos[2], 0.2, atol=1e-6)
    assert np.allclose(m.evaluate(sched["goal_hover_t0"] + 1.0).pos, R.GOAL, atol=1e-6)


def test_closed_loop_flight_follows_planned_path_standin():
    """Controller + allocator + stand-in plant fly the planned mission (the stand-in has no gimbal)."""
    from hoverwise.control.controllers import CascadedPIDController
    from hoverwise.mujoco_env import demo_flight as D
    from hoverwise.mujoco_env import mujoco_standin
    from hoverwise.mujoco_env.mujoco_sim import MuJoCoQuadcopterSim
    env = R.build_environment()
    m, sched, rep = R.build_planned_mission(env)
    sim = MuJoCoQuadcopterSim(engine=mujoco_standin, params=R.PARAMS)
    ctrl = CascadedPIDController(R.PARAMS, allocator=sim.allocator)
    sim.reset(initial_pos=[0.0, 0.0, D.REST_Z + 0.002], initial_thrust=sim.allocator.f_min)
    x = sim.get_state()
    err, pos = [], []
    for k in range(int(sched["touchdown"] / sim.dt)):
        t = k * sim.dt
        r = m.evaluate(min(t, m.total_time))
        u, _ = ctrl.compute_control(t, sim.dt, x, r.pos, r.vel, r.acc, r.yaw, j_d=r.jerk, psi_rate_d=r.yaw_rate)
        x = sim.step(u)
        pos.append(x[0:3].copy()); err.append(np.linalg.norm(x[0:3] - r.pos))
    pos = np.array(pos)
    assert np.all(np.isfinite(pos))
    assert np.sqrt(np.mean(np.square(err[500:]))) < 0.1
    assert env.clearance(pos[::20]).min() > R.ROBOT_RADIUS     # never inside the obstacles


@pytest.mark.parametrize("controller", ["pid", "smc"])
def test_planned_flight_in_real_mujoco(controller):
    mujoco = pytest.importorskip("mujoco")
    with tempfile.TemporaryDirectory() as d:
        env, log, summ, rep = R.fly(controller, d, engine=mujoco)
    assert summ["engine"].startswith("MuJoCo")
    assert summ["finite"] and summ["plan_ok"]
    assert summ["position_rmse_m"] < 0.05
    assert summ["goal_hover_position_rmse_m"] < 0.05
    assert summ["flown_min_clearance_m"] > R.REQUIRED_CLEARANCE
    assert summ["max_roll_pitch_deg"] < 30.0
    assert summ["final_xy_error_m"] < 0.1 and summ["final_height_m"] < 0.3      # landed on the pad
    from hoverwise.allocation import RotorAllocator
    lim = RotorAllocator(R.PARAMS)                                 # rotor thrust limits [0.298, 12] N
    assert lim.f_min - 1e-9 <= summ["thrust_min_N"] and summ["thrust_max_N"] <= lim.f_max + 1e-9


def test_body_camera_matches_ibvs_camera_model():
    """In the generated MuJoCo scene, the fixed camera has the pose of vision.camera.OnboardCamera."""
    mujoco = pytest.importorskip("mujoco")
    from hoverwise.kinematics import euler_to_rot_matrix
    from hoverwise.vision.camera import OnboardCamera
    with tempfile.TemporaryDirectory() as d:
        model = mujoco.MjModel.from_xml_path(R.write_scene(os.path.join(d, "scene.xml")))
    data = mujoco.MjData(model)
    eta = np.array([0.1, -0.2, 0.7])
    R_wb = euler_to_rot_matrix(*eta)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_wb.flatten())
    data.qpos[0:3], data.qpos[3:7] = [1.0, 2.0, 3.0], q
    mujoco.mj_forward(model, data)
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "body_down")
    bid = model.body("quadcopter").id
    cam = OnboardCamera()
    R_wc = R_wb @ cam.R_bc                                        # OpenCV axes: x right, y down, z forward
    R_mj = data.cam_xmat[cid].reshape(3, 3)                       # MuJoCo axes: x right, y up, z backward
    assert np.allclose(R_mj, R_wc @ np.diag([1.0, -1.0, -1.0]), atol=1e-9)
    assert np.allclose(data.cam_xpos[cid], data.xpos[bid] + R_wb @ cam.offset_body, atol=1e-9)
    assert model.cam_fovy[cid] == pytest.approx(cam.intrinsics.vfov_deg, abs=0.01)
