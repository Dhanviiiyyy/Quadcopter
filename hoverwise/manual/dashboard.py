"""Tkinter manual-flight dashboard; the MuJoCo viewer opens in a separate window. Simulation only."""
import tkinter as tk
from tkinter import ttk
import numpy as np

from hoverwise.manual.pilot import ManualCommand, ManualReferenceGenerator, format_telemetry, state_dict


class ControlDashboard:
    def __init__(self, sim, controller, title="Hoverwise | Manual Quadcopter Control"):
        self.sim = sim
        self.controller = controller
        self.command = ManualCommand()
        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry("780x700")
        self.root.minsize(700, 620)
        self.running = True
        self.sim_time = 0.0
        self.takeoff_end = None
        self.ref_position = sim.get_state()[0:3].copy()
        self.reference = ManualReferenceGenerator(self.ref_position)
        self.viewer = None
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(20, self._tick)

    def _build(self):
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="QUADCOPTER MANUAL FLIGHT CONTROL",
                  font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(outer, text="Velocity commands are in m/s; attitude commands are in degrees.").pack(anchor="w", pady=(2, 10))

        controls = ttk.LabelFrame(outer, text="Flight commands", padding=10)
        controls.pack(fill="x")
        self.vars = {}
        specs = [
            ("vx", "Forward velocity Vx (m/s)", -2.0, 2.0, 0.0),
            ("vy", "Lateral velocity Vy (m/s)", -2.0, 2.0, 0.0),
            ("vz", "Vertical velocity Vz (m/s)", -1.0, 1.0, 0.0),
            ("roll_deg", "Roll target (deg)", -20.0, 20.0, 0.0),
            ("pitch_deg", "Pitch target (deg)", -20.0, 20.0, 0.0),
            ("yaw_deg", "Yaw target (deg)", -180.0, 180.0, 0.0),
        ]
        for key, label, lo, hi, initial in specs:
            row = ttk.Frame(controls)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=label, width=27).pack(side="left")
            var = tk.DoubleVar(value=initial)
            self.vars[key] = var
            value_label = ttk.Label(row, width=8, text=f"{initial:.1f}")
            value_label.pack(side="right")
            scale = ttk.Scale(row, from_=lo, to=hi, variable=var, orient="horizontal",
                              command=lambda value, k=key, lab=value_label: self._slider_changed(k, lab, value))
            scale.pack(side="left", fill="x", expand=True, padx=8)

        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=10)
        ttk.Button(buttons, text="ARM / TAKE OFF", command=self.arm).pack(side="left", padx=(0, 6))
        ttk.Button(buttons, text="HOVER", command=self.hover).pack(side="left", padx=6)
        ttk.Button(buttons, text="LAND", command=self.land).pack(side="left", padx=6)
        ttk.Button(buttons, text="RESET", command=self.reset).pack(side="left", padx=6)
        ttk.Button(buttons, text="EMERGENCY STOP", command=self.emergency_stop).pack(side="right")

        telemetry_frame = ttk.LabelFrame(outer, text="Live telemetry", padding=10)
        telemetry_frame.pack(fill="both", expand=True)
        self.telemetry = tk.StringVar(value="Waiting for simulation...")
        ttk.Label(telemetry_frame, textvariable=self.telemetry, justify="left",
                  font=("Consolas", 11)).pack(anchor="nw")
        self.status = tk.StringVar(value="DISARMED — click ARM / TAKE OFF to begin")
        ttk.Label(outer, textvariable=self.status, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 0))
        ttk.Label(outer, text="Safety: simulation only. Emergency stop sets the motors to minimum thrust.",
                  foreground="#9b3b31").pack(anchor="w", pady=(4, 0))

    def _slider_changed(self, key, label, value):
        number = float(value)
        setattr(self.command, key, number)
        label.configure(text=f"{number:.1f}")

    def _set_sliders(self, **values):
        for key, value in values.items():
            self.vars[key].set(value)
            setattr(self.command, key, value)

    def arm(self):
        x = self.sim.get_state()
        self.reference.reset(x[0:3], x[8])        # start the reference where the vehicle is
        self.controller.reset()
        self.command.armed = True
        # gentle 2 s climb, then the reference holds the reached altitude
        self.takeoff_end = self.sim_time + 2.0
        self._set_sliders(vz=0.45)
        self.status.set("ARMED — taking off; automatic climb will stop after 2 seconds")

    def hover(self):
        x = self.sim.get_state()
        self._set_sliders(vx=0.0, vy=0.0, vz=0.0, roll_deg=0.0, pitch_deg=0.0,
                          yaw_deg=float(np.rad2deg(x[8])))
        self.status.set("HOVER — zero velocity and level attitude command")

    def land(self):
        self._set_sliders(vx=0.0, vy=0.0, vz=-0.25, roll_deg=0.0, pitch_deg=0.0)
        self.command.armed = True
        self.status.set("LANDING — descending slowly; click HOVER to stop descent")

    def emergency_stop(self):
        self.command.armed = False
        self._set_sliders(vx=0.0, vy=0.0, vz=0.0, roll_deg=0.0, pitch_deg=0.0)
        self.status.set("DISARMED — motors at minimum thrust")

    def reset(self):
        if self.viewer is not None and self.viewer.is_running():
            with self.viewer.lock():
                self.sim.reset(initial_pos=np.array([0.0, 0.0, 0.202]),
                               initial_thrust=self.sim.allocator.f_min)
        else:
            self.sim.reset(initial_pos=np.array([0.0, 0.0, 0.202]),
                           initial_thrust=self.sim.allocator.f_min)
        self.controller.reset()
        self.sim_time = 0.0
        self.takeoff_end = None
        self.ref_position = self.sim.get_state()[0:3].copy()
        self.reference.reset(self.ref_position)
        self.command = ManualCommand()
        self._set_sliders(vx=0.0, vy=0.0, vz=0.0, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0)
        self.status.set("RESET — disarmed")

    def _tick(self):
        if not self.running:
            return
        # a few fixed MuJoCo steps per GUI refresh for smooth real-time motion
        steps_per_tick = max(1, int(round(0.02 / self.sim.dt)))
        for _ in range(steps_per_tick):
            if self.takeoff_end is not None and self.sim_time >= self.takeoff_end:
                self._set_sliders(vz=0.0)
                self.takeoff_end = None
                self.status.set("HOVERING — adjust velocity and attitude sliders")
            x = self.sim.get_state()
            if self.command.armed:
                p_d, v_d, a_d, psi_d = self.reference.update(self.command, self.sim.dt)
                u, _diag = self.controller.compute_control(
                    self.sim_time, self.sim.dt, x, p_d, v_d, a_d, psi_d)
                if self.viewer is not None and self.viewer.is_running():
                    with self.viewer.lock():
                        self.sim.step(u)
                else:
                    self.sim.step(u)
            else:
                # idle thrust while landed or disarmed, as in the MuJoCo demo
                idle = np.full(4, self.sim.allocator.f_min)
                if self.viewer is not None and self.viewer.is_running():
                    with self.viewer.lock():
                        self.sim.step_thrusts(idle)
                else:
                    self.sim.step_thrusts(idle)
            self.sim_time += self.sim.dt
        if hasattr(self, "viewer") and self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()
        current = self.sim.get_state()
        self.telemetry.set(format_telemetry(state_dict(self.sim.get_state(), self.sim_time, self.sim.thrusts)))
        self.root.after(20, self._tick)

    def attach_viewer(self, viewer):
        self.viewer = viewer

    def close(self):
        self.running = False
        self.root.destroy()

    def run(self):
        self.root.mainloop()
