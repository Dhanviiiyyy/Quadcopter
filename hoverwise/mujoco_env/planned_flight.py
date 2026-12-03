"""
Planned flight in MuJoCo: the project's planning and control pipeline flown in MuJoCo physics.

    obstacle field (Environment3D)  ->  A* route (AStarPlanner3D)
    ->  minimum-snap trajectory with clearance refinement and tilt / thrust feasibility check
        (planning.pipeline.build_safe_trajectory)
    ->  cascaded PID or SMC (desired thrust and attitude from flatness, computed-torque attitude loop)
    ->  constrained rotor allocation  ->  MuJoCo plant (thrust-driven, gravity on)

Mission: take off from the pad, fly the planned route to a viewpoint next to the red vehicle, hover,
fly a second planned route back, land and disarm. The flight loop is demo_flight.run_flight, the same
one used by run_demo.py.

Camera: the gimbal is SCRIPTED (it points at the known position of the red vehicle); this demo does
not use camera images and does not run IBVS. IBVS runs in the NumPy vision simulation (hoverwise.vision).
The generated scene also contains a fixed, downward camera "body_down" rigidly mounted like the IBVS
camera model (vision.camera.OnboardCamera: 5 cm below the centre of mass, image top = vehicle nose),
so that view can be inspected in the viewer; it is only a viewpoint and does not affect the flight.

The added pillars are visual-only geoms (no contacts): the planner's clearance, not the contact
solver, keeps the vehicle away from them.
"""
import json
import os
import warnings

import numpy as np

from hoverwise.dynamics import QuadcopterParams
from hoverwise.mujoco_env import demo_flight as D
from hoverwise.planning.path_planning import AStarPlanner3D, Environment3D, Obstacle3D
from hoverwise.planning.pipeline import build_safe_trajectory
from hoverwise.planning.references import Mission

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_XML = os.path.join(ROOT, "models", "quadcopter.xml")

# same plant settings as run_demo.py
PARAMS = QuadcopterParams(enable_ground_effect=False, enable_rotor_gyro=False)
ROBOT_RADIUS = PARAMS.arm_length + PARAMS.prop_radius          # 0.325 m
REQUIRED_CLEARANCE = ROBOT_RADIUS + 0.125                       # 0.45 m for the reference trajectory
PLANNER_MARGIN = 0.60                                           # obstacle inflation used by A*
CRUISE_Z = 2.0
START = np.array([0.0, 0.0, CRUISE_Z])
GOAL = np.array([7.5, 7.5, 2.5])                                # viewpoint next to the red vehicle (6, 6, 0.4)
CRUISE_SPEED = 1.0
GOAL_HOVER_S = 3.0


def scene_props():
    """Obstacles of models/quadcopter.xml inside the planning bounds, as planner obstacles."""
    return [
        Obstacle3D("cylinder", center=np.array([5.0, 3.0, 0.0]), radius=0.4, height=5.0),      # tree1_trunk
        Obstacle3D("sphere", center=np.array([5.0, 3.0, 5.5]), radius=1.4),                    # tree1_leaves
        Obstacle3D("cylinder", center=np.array([8.0, 10.0, 0.0]), radius=0.45, height=6.0),    # tree2_trunk
        Obstacle3D("sphere", center=np.array([8.0, 10.0, 6.5]), radius=1.6),                   # tree2_leaves
        Obstacle3D("box", center=np.array([6.0, 6.0, 0.4]), size=np.array([2.4, 1.2, 0.8])),   # anomaly_vehicle
    ]


def added_pillars():
    """Extra pillars placed across the direct route (drawn into the scene by write_scene)."""
    return [
        Obstacle3D("cylinder", center=np.array([3.0, 3.0, 0.0]), radius=0.5, height=4.5),
        Obstacle3D("cylinder", center=np.array([5.5, 5.5, 0.0]), radius=0.5, height=4.5),
        Obstacle3D("cylinder", center=np.array([2.0, 6.0, 0.0]), radius=0.5, height=4.5),
    ]


def build_environment() -> Environment3D:
    env = Environment3D(bounds=((-2.0, 10.0), (-2.0, 12.0), (0.0, 9.0)), safety_margin=PLANNER_MARGIN)
    for o in scene_props() + added_pillars():
        env.add_obstacle(o)
    return env


def obstacle_xml() -> str:
    """MJCF geoms for the added pillars (visual only: contype = conaffinity = 0)."""
    out = []
    for i, o in enumerate(added_pillars()):
        c = o.center
        out.append(f'<geom name="added_pillar_{i}" contype="0" conaffinity="0" rgba="0.55 0.45 0.35 1" '
                   f'type="cylinder" size="{o.radius} {o.height / 2}" pos="{c[0]} {c[1]} {c[2] + o.height / 2}"/>')
    return "\n    ".join(out)


# Body-fixed downward camera with the IBVS camera geometry. MuJoCo cameras look along their -z axis with
# +y up in the image, so the OpenCV axes of OnboardCamera (x_C = -y_B, y_C = -x_B, z_C = -z_B) become
# xyaxes = (x_C, -y_C) = (0 -1 0, 1 0 0). fovy = vertical FOV of the 320 x 240, 80 deg hFOV camera.
BODY_CAMERA_XML = ('<camera name="body_down" mode="fixed" pos="0 0 -0.05" xyaxes="0 -1 0 1 0 0" '
                   'fovy="64.36"/>')


def write_scene(path) -> str:
    """Copy of models/quadcopter.xml with the pillars and the body-fixed camera added."""
    xml = open(MODEL_XML, encoding="utf-8").read()
    assert xml.count("</worldbody>") == 1
    xml = xml.replace("</worldbody>", "    " + obstacle_xml() + "\n  </worldbody>", 1)
    body_tag = '<body name="quadcopter"'
    i = xml.index(body_tag)
    j = xml.index(">", i) + 1
    xml = xml[:j] + "\n      " + BODY_CAMERA_XML + xml[j:]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
    return path


def plan_leg(env, a, b, resolution=0.6):
    """A* route a -> b, then a clearance-checked, feasible minimum-snap trajectory along it."""
    path, info = AStarPlanner3D(env, resolution=resolution).plan(a, b)
    if not info["success"]:
        raise RuntimeError(f"A* failed: {info.get('status')}")
    traj, rep = build_safe_trajectory(path, env, REQUIRED_CLEARANCE, PARAMS, average_speed=CRUISE_SPEED)
    return path, traj, rep


def build_planned_mission(env):
    """Take-off -> planned leg out -> hover at the goal -> planned leg back -> land.
    Returns (mission, schedule, report); the schedule has the keys used by demo_flight.run_flight."""
    m = Mission([START[0], START[1], D.REST_Z], 0.0)
    m.move(START.tolist(), speed=0.8)                              # take-off (straight up)
    m.hover(1.0)
    path_out, traj_out, rep_out = plan_leg(env, START, GOAL)
    path_back, traj_back, rep_back = plan_leg(env, GOAL, START)
    sched = {"sweep_t0": m.total_time, "sweep_t1": m.total_time}   # no gimbal sweep: lock on from the first leg
    sched["leg_out_t0"] = m.total_time
    m.follow(traj_out, end=GOAL)
    sched["goal_hover_t0"] = m.total_time
    m.hover(GOAL_HOVER_S)
    sched["goal_hover_t1"] = m.total_time
    m.follow(traj_back, end=START)
    sched["track_t1"] = m.total_time
    m.hover(1.0)
    sched["land_t0"] = m.total_time
    m.move([START[0], START[1], D.REST_Z], speed=0.4)              # landing
    sched["touchdown"] = m.total_time
    m.hover(1.0)
    sched["disarm_t0"] = m.total_time
    sched["end"] = m.total_time + 1.5                              # + propeller spin-down
    report = {"out": rep_out, "back": rep_back, "path_out": path_out, "path_back": path_back}
    return m, sched, report


def engine_label(sim) -> str:
    """'MuJoCo <version>' for real MuJoCo; the stand-in test double is labelled as such."""
    mj = sim.mj
    if getattr(mj, "__name__", "") == "mujoco":
        return f"MuJoCo {getattr(mj, '__version__', '?')}"
    return "stand-in engine (NOT MuJoCo)"


def make_sim_and_controller(controller, xml_path, engine=None):
    from hoverwise.control.controllers import CascadedPIDController, SlidingModeController
    from hoverwise.mujoco_env.mujoco_sim import MuJoCoQuadcopterSim
    if engine is None:
        import mujoco as engine
    sim = MuJoCoQuadcopterSim(xml_path=xml_path, engine=engine, params=PARAMS)
    C = {"pid": CascadedPIDController, "smc": SlidingModeController}[controller]
    return sim, C(PARAMS, allocator=sim.allocator)


def fly(controller="pid", out_dir=None, engine=None, on_step=None, pace_realtime=False, sim_ctrl=None):
    """Plans and flies the mission. Returns (environment, log, summary, planning report)."""
    env = build_environment()
    out_dir = out_dir or os.path.join(ROOT, "results", "demo")
    scene = write_scene(os.path.join(out_dir, "planned_scene.xml"))
    sim, ctrl = sim_ctrl if sim_ctrl else make_sim_and_controller(controller, scene, engine)
    mission, sched, rep = build_planned_mission(env)
    log = D.run_flight(sim, ctrl, mission, sched, on_step=on_step, pace_realtime=pace_realtime)
    t, pos = log["t"], log["x"][:, 0:3]
    err = np.linalg.norm(pos - log["ref"], axis=1)
    goal = (t >= sched["goal_hover_t0"] + 1.0) & (t < sched["goal_hover_t1"])
    with warnings.catch_warnings():                                # summarize's gimbal-sweep window is empty here
        warnings.simplefilter("ignore", RuntimeWarning)
        summ = D.summarize(log)
    summ.pop("hover_position_rmse_m", None)
    summ.update(controller=ctrl.name,
                engine=engine_label(sim),
                plan_ok=bool(rep["out"]["ok"] and rep["back"]["ok"]),
                waypoints_out=int(len(rep["path_out"])), waypoints_back=int(len(rep["path_back"])),
                goal_hover_position_rmse_m=float(np.sqrt(np.mean(err[goal] ** 2))),
                goal_hover_xy_error_m=float(np.linalg.norm(pos[goal][-1, :2] - GOAL[:2])),
                trajectory_min_clearance_m=float(min(rep["out"]["clearance"]["min_clearance_m"],
                                                     rep["back"]["clearance"]["min_clearance_m"])),
                flown_min_clearance_m=float(env.clearance(pos[t < sched["touchdown"]]).min()),
                required_clearance_m=REQUIRED_CLEARANCE, robot_radius_m=ROBOT_RADIUS)
    return env, log, summ, rep


def save(env, log, summ, rep, out_dir):
    """Writes planned_demo_summary_<controller>.json and planned_demo_topview_<controller>.png; returns the plot path."""
    tag = "smc" if "sliding" in summ["controller"].lower() else "pid"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"planned_demo_summary_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    t, X = log["t"], log["x"]
    s = log["sched"]
    cruise = X[(t >= s["leg_out_t0"]) & (t < s["track_t1"]), 2]
    z_lo, z_hi = cruise.min(), cruise.max()

    def z_extent(o):
        if o.kind == "sphere":
            return o.center[2] - o.radius, o.center[2] + o.radius
        if o.kind == "cylinder":
            return o.center[2], o.center[2] + o.height
        return o.center[2] - o.size[2] / 2, o.center[2] + o.size[2] / 2

    for o in env.obstacles:
        lo, hi = z_extent(o)
        at_alt = hi >= z_lo and lo <= z_hi          # does it reach the flight altitude band?
        style = dict(color="0.45") if at_alt else dict(facecolor="none", edgecolor="0.6", hatch="///", lw=0.6)
        if o.kind == "box":
            ax.add_patch(plt.Rectangle(o.center[:2] - o.size[:2] / 2, o.size[0], o.size[1], **style))
        else:
            ax.add_patch(plt.Circle(o.center[:2], o.radius, **style))
            if at_alt:
                ax.add_patch(plt.Circle(o.center[:2], o.radius + PLANNER_MARGIN, fill=False, ls=":", color="0.55"))
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color="0.45", label=f"obstacle at flight altitude ({z_lo:.1f}-{z_hi:.1f} m)"))
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, facecolor="none", edgecolor="0.6", hatch="///",
                               label="below / above the route (canopy, red vehicle)"))
    P = log["x"][:, 0:3]
    ax.plot(log["ref"][:, 0], log["ref"][:, 1], "--", c="k", lw=1, label="reference (min-snap)")
    ax.plot(P[:, 0], P[:, 1], c="C0", lw=1.4, label=f"flown ({summ.get('engine', 'sim')})")
    ax.plot(*rep["path_out"][:, :2].T, "o-", c="C3", ms=3, lw=0.8, label="A* waypoints (out)")
    ax.plot(*rep["path_back"][:, :2].T, "s-", c="C1", ms=3, lw=0.8, label="A* waypoints (back)")
    ax.plot(*D.ANOMALY[:2], "rs", label="red vehicle")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"Planned flight, top view ({summ['controller']})")
    path = os.path.join(out_dir, f"planned_demo_topview_{tag}.png")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path
