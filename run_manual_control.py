"""Manual flight: MuJoCo viewer plus a Tkinter dashboard with velocity / tilt / yaw sliders and
ARM, TAKE OFF, HOVER, LAND, RESET and EMERGENCY STOP. The pilot sets references, never rotor thrusts;
the cascaded PID controller and rotor allocation fly the vehicle. Needs MuJoCo and Tkinter.

Run:  python run_manual_control.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    import mujoco
    import mujoco.viewer
    from hoverwise.dynamics import QuadcopterParams
    from hoverwise.control.controllers import CascadedPIDController
    from hoverwise.mujoco_env.mujoco_sim import MuJoCoQuadcopterSim
    from hoverwise.manual.dashboard import ControlDashboard

    # same plant assumptions as the MuJoCo flight demo
    params = QuadcopterParams(enable_ground_effect=False, enable_rotor_gyro=False)
    sim = MuJoCoQuadcopterSim(
        xml_path=os.path.join(ROOT, "models", "quadcopter.xml"),
        engine=mujoco,
        params=params,
    )
    sim.reset(initial_pos=[0.0, 0.0, 0.202], initial_thrust=sim.allocator.f_min)
    controller = CascadedPIDController(params, allocator=sim.allocator)
    controller.reset()

    viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
    dashboard = ControlDashboard(sim, controller)
    dashboard.attach_viewer(viewer)
    try:
        dashboard.run()
    finally:
        if viewer.is_running():
            viewer.close()


if __name__ == "__main__":
    main()
