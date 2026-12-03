"""
Manual flight in MuJoCo: the pilot's command, the reference it produces, and telemetry text.

The pilot never sets rotor thrusts. Velocity commands (vx forward, vy left in the heading frame, vz up)
integrate into a reference position; roll / pitch tilt targets become the acceleration that tilt
produces, a_x = g tan(theta) forward and a_y = -g tan(phi) to the left (the flatness tilt relation of
hoverwise.kinematics.tilt_from_force, inverted); the yaw target is approached at a limited rate.
The cascaded PID controller, rotor allocation and MuJoCo plant then fly the vehicle. Simulation only.
"""
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------
# Pilot command
# ----------------------------------------------------------------------------

@dataclass
class ManualCommand:
    armed: bool = False
    vx: float = 0.0          # m/s, forward  (heading frame)
    vy: float = 0.0          # m/s, left     (heading frame)
    vz: float = 0.0          # m/s, up
    roll_deg: float = 0.0    # roll target  -> sideways acceleration  a_y = -g tan(phi)   (heading frame)
    pitch_deg: float = 0.0   # pitch target -> forward acceleration   a_x =  g tan(theta) (heading frame)
    yaw_deg: float = 0.0     # absolute heading target


# ----------------------------------------------------------------------------
# Command -> controller reference (p_d, v_d, a_d, psi_d)
# ----------------------------------------------------------------------------

G = 9.81
MAX_YAW_RATE = 1.0        # rad/s
MAX_REF_ACC = 5.0         # m/s^2   limit on the reference acceleration
MAX_TILT_SPEED = 2.0      # m/s     speed that tilt commands can build up
TILT_DECAY_TAU = 1.0      # s       decay of the tilt-built speed once the tilt is released
Z_FLOOR = 0.10            # m       reference never goes below this (landing presses onto the pad)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class ManualReferenceGenerator:
    """Integrates the pilot's command into a smooth, acceleration-limited reference."""

    def __init__(self, position, yaw=0.0):
        self.reset(position, yaw)

    def reset(self, position, yaw=0.0):
        self.p = np.array(position, dtype=float)
        self.v = np.zeros(3)
        self.v_tilt = np.zeros(2)
        self.yaw = float(yaw)

    def update(self, cmd, dt):
        """Returns (p_d, v_d, a_d, psi_d) for one controller step of length dt."""
        # rate-limited heading
        dy = _wrap(np.radians(cmd.yaw_deg) - self.yaw)
        self.yaw = float(_wrap(self.yaw + np.clip(dy, -MAX_YAW_RATE * dt, MAX_YAW_RATE * dt)))
        c, s = np.cos(self.yaw), np.sin(self.yaw)

        # tilt targets -> acceleration in the heading frame -> world frame
        a_b = G * np.array([np.tan(np.radians(cmd.pitch_deg)), -np.tan(np.radians(cmd.roll_deg))])
        if np.linalg.norm(a_b) > 1e-6:
            a_w = np.array([c * a_b[0] - s * a_b[1], s * a_b[0] + c * a_b[1]])
            self.v_tilt = self.v_tilt + a_w * dt
            n = np.linalg.norm(self.v_tilt)
            if n > MAX_TILT_SPEED:
                self.v_tilt *= MAX_TILT_SPEED / n
        else:
            self.v_tilt = self.v_tilt * np.exp(-dt / TILT_DECAY_TAU)

        # velocity commands rotated into the world frame, then acceleration-limited
        v_new = np.array([c * cmd.vx - s * cmd.vy, s * cmd.vx + c * cmd.vy, cmd.vz])
        v_new[:2] += self.v_tilt
        dv = v_new - self.v
        n = np.linalg.norm(dv)
        if n > MAX_REF_ACC * dt:
            dv *= MAX_REF_ACC * dt / n
        a_d = dv / dt
        self.v = self.v + dv
        self.p = self.p + self.v * dt
        if self.p[2] <= Z_FLOOR:
            self.p[2] = Z_FLOOR
            self.v[2] = max(self.v[2], 0.0)
        return self.p.copy(), self.v.copy(), a_d, self.yaw


# ----------------------------------------------------------------------------
# Telemetry
# ----------------------------------------------------------------------------

def state_dict(x, t, thrusts):
    """x = 12-state [p, v, eta, omega_B]; thrusts = four rotor thrusts [N]."""
    x = np.asarray(x, dtype=float)
    return dict(t=float(t), pos=x[0:3].copy(), vel=x[3:6].copy(),
                euler_deg=np.degrees(x[6:9]), omega_dps=np.degrees(x[9:12]),
                speed=float(np.linalg.norm(x[3:6])), thrusts=np.asarray(thrusts, dtype=float).copy())


def format_telemetry(d):
    """Multi-line text block shown in the dashboard."""
    p, v, e, w, f = d["pos"], d["vel"], d["euler_deg"], d["omega_dps"], d["thrusts"]
    return (f"time        {d['t']:7.2f} s\n"
            f"position    x {p[0]:7.3f}   y {p[1]:7.3f}   z {p[2]:7.3f} m\n"
            f"velocity    x {v[0]:7.3f}   y {v[1]:7.3f}   z {v[2]:7.3f} m/s   |v| {d['speed']:.2f}\n"
            f"attitude    roll {e[0]:6.1f}   pitch {e[1]:6.1f}   yaw {e[2]:7.1f} deg\n"
            f"body rates  p {w[0]:7.1f}   q {w[1]:7.1f}   r {w[2]:7.1f} deg/s\n"
            f"rotor thrust  " + "  ".join(f"{x:5.2f}" for x in f) + " N   (total %.2f N)" % f.sum())
