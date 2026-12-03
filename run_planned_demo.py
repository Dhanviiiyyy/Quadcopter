"""
Planned flight in MuJoCo: A* route -> minimum-snap trajectory -> PID / SMC -> rotor allocation -> MuJoCo.

The quadcopter takes off, flies an A*-planned, clearance-checked minimum-snap route around pillars and
trees to a viewpoint next to the red vehicle, hovers, flies a planned route back and lands. The gimbal is
scripted to point at the red vehicle; this demo does NOT run IBVS (see ui/ for IBVS vs PBVS).
The "body" camera is a fixed downward camera with the IBVS camera geometry (5 cm below the centre of mass).

    python run_planned_demo.py                       # MuJoCo viewer, real-time, chase camera
    python run_planned_demo.py --controller smc
    python run_planned_demo.py --camera overview     # chase | closeup | overview | onboard (gimbal) | body | free
    python run_planned_demo.py --headless            # no viewer; writes the summary and a top-view plot

Outputs: results/demo/planned_demo_summary_<pid|smc>.json, planned_demo_topview_<pid|smc>.png, planned_scene.xml
"""
import argparse
import os
import sys
import time

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

from hoverwise.mujoco_env import planned_flight as P  # noqa: E402

KEYS = ["position_rmse_m", "position_max_error_m", "goal_hover_position_rmse_m", "max_roll_pitch_deg",
        "trajectory_min_clearance_m", "flown_min_clearance_m", "required_clearance_m", "robot_radius_m",
        "thrust_min_N", "thrust_max_N", "final_xy_error_m", "anomaly_los_error_mean_deg"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", choices=["pid", "smc"], default="pid")
    ap.add_argument("--headless", action="store_true", help="run without the viewer (faster than real time)")
    ap.add_argument("--camera", default="chase", choices=["chase", "closeup", "overview", "onboard", "body", "free"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "demo"))
    a = ap.parse_args()
    viewer = None
    if a.headless:
        env, log, summ, rep = P.fly(a.controller, a.out)
    else:
        import mujoco
        import mujoco.viewer
        scene = P.write_scene(os.path.join(a.out, "planned_scene.xml"))
        sim, ctrl = P.make_sim_and_controller(a.controller, scene, mujoco)
        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        if a.camera == "free":
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = sim.body_id
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 4.5, 140.0, -25.0
        else:
            name = {"chase": "chase_cam", "closeup": "closeup_cam", "overview": "overview_cam",
                    "onboard": "surveillance_cam", "body": "body_down"}[a.camera]
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if a.camera in ("onboard", "body"):
                viewer.opt.geomgroup[2] = 0                         # hide the landing gear in onboard views
        stride = max(1, int(round(1.0 / 60.0 / sim.dt)))           # redraw at about 60 Hz

        def on_step(k, t, sim_, row):
            if k % stride == 0:
                if not viewer.is_running():
                    return False
                viewer.sync()

        env, log, summ, rep = P.fly(a.controller, a.out, on_step=on_step, pace_realtime=True, sim_ctrl=(sim, ctrl))
    path = P.save(env, log, summ, rep, a.out)
    print(f"{summ['engine']} | controller {summ['controller']} | plan_ok={summ['plan_ok']} | "
          f"A* waypoints out/back {summ['waypoints_out']}/{summ['waypoints_back']} | flight {summ['flight_time_s']:.1f} s")
    for k in KEYS:
        print(f"  {k:28s}: {summ[k]:.4f}")
    print(f"Summary and top view: {path}")
    if viewer is not None:
        while viewer.is_running():                                   # keep the window open until closed
            time.sleep(0.1)
        viewer.close()
    return 0 if summ["finite"] and summ["plan_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
