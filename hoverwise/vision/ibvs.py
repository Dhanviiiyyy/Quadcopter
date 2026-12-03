"""
PI image-based visual servoing (IBVS) on a de-rotated virtual camera, and the conversion of
IBVS velocity commands into position / velocity set-points for the feedback controller.
See docs/HOVERWISE_MATHEMATICAL_MODEL.pdf, "Camera model and image-based visual servoing".

Point interaction matrix (Chaumette & Hutchinson 2006), camera twist (v_c, w_c) in {C}:
    [xdot]   [-1/Z   0   x/Z    xy    -(1+x^2)   y ] [v_c]
    [ydot] = [  0  -1/Z  y/Z  1+y^2    -xy      -x ] [w_c]
On a quadcopter w_cx, w_cy are not free (roll/pitch produce translation), so the law
servos the level virtual camera {V}, moved only by u_c = (v_x, v_y, v_z, w_z).
For s = (x_v, y_v, Z, alpha):
    sdot = L_v u_c,   L_v = [[-1/Z, 0, x/Z, y], [0, -1/Z, y/Z, -x], [0, 0, -1, 0], [0, 0, 0, -1]]
det L_v = 1/Z^2, so L_v is always invertible.

PI law:   u_c = -L_hat^{-1} (Lam e + Lam_i int e)
The integral removes the lag d = v_t / lam behind a target moving at v_t. Anti-windup:
integrate only while |e_k| < int_zone and the command is unsaturated, clamp to
+-int_limit. L_hat uses the area-based depth ("estimated") or Z* ("desired").

To the vehicle:   v_world = R_z(psi) R_bc u_c[0:3],   psi_dot = -w_z,
limited to v_max_xy, v_max_z, w_max.

Target loss:  TRACKING -> COAST (command decays with tau_coast, up to t_hover)
  -> HOVER (zero velocity, up to t_search) -> SEARCH (climb at v_search up to z_search_max).
Re-acquisition returns to TRACKING; the integral survives a short COAST gap and is
reset after HOVER/SEARCH.
"""
from dataclasses import dataclass, field

import numpy as np

from hoverwise.kinematics import rot_z
from hoverwise.vision.camera import OnboardCamera
from hoverwise.vision.detection import VisualFeatures, wrap


# ----------------------------------------------------------------------------
# IBVS controller
# ----------------------------------------------------------------------------

def point_interaction_matrix(x: float, y: float, Z: float) -> np.ndarray:
    """2x6 interaction matrix of a normalised image point (camera twist [v; w] in camera frame)."""
    return np.array([[-1.0 / Z, 0.0, x / Z, x * y, -(1.0 + x * x), y],
                     [0.0, -1.0 / Z, y / Z, 1.0 + y * y, -x * y, -x]])


def virtual_interaction_matrix(x: float, y: float, Z: float) -> np.ndarray:
    """4x4 interaction matrix of s = (x, y, Z, alpha) for u = (v_x, v_y, v_z, w_z) of the level camera."""
    return np.array([[-1.0 / Z, 0.0, x / Z, y],
                     [0.0, -1.0 / Z, y / Z, -x],
                     [0.0, 0.0, -1.0, 0.0],
                     [0.0, 0.0, 0.0, -1.0]])


@dataclass
class IBVSGains:
    # tuned with experiments/vision/run_vision_tuning.py
    lam: np.ndarray = field(default_factory=lambda: np.array([1.3, 1.3, 1.2, 0.8]))   # per feature (1/s)
    lam_i: np.ndarray = field(default_factory=lambda: np.array([0.6, 0.6, 0.0, 0.6]))   # integral (1/s^2)
    int_limit: float = 1.5                      # clamp on |int e| per component
    int_zone: np.ndarray = field(default_factory=lambda: np.array([0.3, 0.3, 0.3, 0.3]))    # integrate only below
    v_max_xy: float = 1.5                       # m/s
    v_max_z: float = 0.8                        # m/s
    w_max: float = 0.8                          # rad/s
    depth_mode: str = "estimated"               # "estimated" | "desired"
    Z_min: float = 0.5                          # m, floor on the depth used in L_hat
    tau_coast: float = 0.3                      # s, command decay after target loss
    t_hover: float = 0.5                        # s, end of coasting
    t_search: float = 2.0                       # s, start of search climb
    v_search: float = 0.3                       # m/s climb while searching
    z_search_max: float = 6.0                   # m


@dataclass
class IBVSCommand:
    v_world: np.ndarray        # (3,) m/s
    psi_rate: float            # rad/s
    mode: str                  # TRACKING | COAST | HOVER | SEARCH
    u_cam: np.ndarray = None   # (v_x, v_y, v_z, w_z) of the virtual camera (unsaturated)
    saturated: bool = False


class IBVSController:
    def __init__(self, camera: OnboardCamera, Z_star: float, gains: IBVSGains = None):
        self.camera, self.Z_star = camera, Z_star
        self.g = gains if gains is not None else IBVSGains()
        self.reset()

    def reset(self):
        self.int_e = np.zeros(4)
        self.t_lost = 0.0
        self.last = IBVSCommand(np.zeros(3), 0.0, "HOVER", np.zeros(4))
        self.Z_last = self.Z_star

    # ------------------------------------------------------------------ law
    def camera_command(self, f: VisualFeatures, dt: float) -> np.ndarray:
        """u_c = -L_hat^{-1}(Lam e + Lam_i int e) for the virtual camera."""
        g = self.g
        x, y = f.xy_v
        Z = f.Z_hat if (g.depth_mode == "estimated" and f.depth_valid) else (
            self.Z_last if g.depth_mode == "estimated" else self.Z_star)
        Z = max(Z, g.Z_min)
        e = f.e.copy()
        if not f.depth_valid:
            e[2] = 0.0                                   # do not servo height on a clipped blob
        if not f.alpha_valid:
            e[3] = 0.0                                   # yaw held if the heading marker is not seen
        integrate = (np.abs(e) < g.int_zone) & (not self.last.saturated)
        self.int_e = np.clip(self.int_e + np.where(integrate, e * dt, 0.0), -g.int_limit, g.int_limit)
        L = virtual_interaction_matrix(x, y, Z)
        return -np.linalg.solve(L, g.lam * e + g.lam_i * self.int_e)

    def camera_to_world(self, u_c: np.ndarray, psi: float):
        v_world = rot_z(psi) @ self.camera.R_bc @ u_c[:3]
        return v_world, -u_c[3]

    def _limit(self, v, w):
        g = self.g
        sat = False
        n = np.linalg.norm(v[:2])
        if n > g.v_max_xy:
            v = v.copy(); v[:2] *= g.v_max_xy / n; sat = True
        if abs(v[2]) > g.v_max_z:
            v = v.copy(); v[2] = np.sign(v[2]) * g.v_max_z; sat = True
        if abs(w) > g.w_max:
            w = np.sign(w) * g.w_max; sat = True
        return v, float(w), sat

    def update(self, f: VisualFeatures, psi: float, z_meas: float, dt: float) -> IBVSCommand:
        """One camera frame. f: features (or invalid), psi: measured yaw, z_meas: measured altitude,
        dt: time since the previous frame."""
        g = self.g
        if f.valid:
            if self.last.mode in ("HOVER", "SEARCH"):
                # re-acquired after a loss > t_hover: the old integral is stale. Short COAST gaps
                # keep it, so isolated dropped frames do not bring back the v/lambda lag.
                self.int_e[:] = 0.0
            self.t_lost = 0.0
            if f.depth_valid:
                self.Z_last = f.Z_hat
            u_c = self.camera_command(f, dt)
            v, w = self.camera_to_world(u_c, psi)
            v, w, sat = self._limit(v, w)
            self.last = IBVSCommand(v, w, "TRACKING", u_c, sat)
            return self.last
        # target not detected
        self.t_lost += dt
        if self.t_lost <= g.t_hover:
            decay = np.exp(-dt / g.tau_coast)
            base = self.last.v_world if self.last.mode in ("TRACKING", "COAST") else np.zeros(3)
            cmd = IBVSCommand(base * decay, self.last.psi_rate * decay, "COAST", np.zeros(4))
        elif self.t_lost <= g.t_search:
            cmd = IBVSCommand(np.zeros(3), 0.0, "HOVER", np.zeros(4))
        else:
            vz = g.v_search if z_meas < g.z_search_max else 0.0
            cmd = IBVSCommand(np.array([0.0, 0.0, vz]), 0.0, "SEARCH", np.zeros(4))
        self.last = cmd
        return cmd


# ----------------------------------------------------------------------------
# Vision -> set-point bridge
#   v_d   = first-order filtered IBVS velocity (tau_v)
#   a_d   = dv_d/dt, limited to a_max_xy (horizontal norm) and a_max_z
#   p_d  += v_d dt, kept within `leash` of the measured position
#   psi_d += psi_dot dt, kept within `yaw_leash` of the measured yaw;   j_d = 0
# The result is an ordinary (p_d, v_d, a_d, psi_d) reference for the feedback controllers.
# ----------------------------------------------------------------------------

@dataclass
class SetpointParams:
    tau_v: float = 0.15       # s
    a_max_xy: float = 1.5     # m/s^2, horizontal norm (keeps the tilt - and the target - inside the camera view)
    a_max_z: float = 1.0      # m/s^2
    leash: float = 0.6        # m
    yaw_leash: float = 0.5    # rad


class VisionSetpointGenerator:
    def __init__(self, params: SetpointParams = None):
        self.p = params if params is not None else SetpointParams()
        self.initialized = False

    def reset(self, p_meas: np.ndarray, psi_meas: float):
        self.p_d = np.array(p_meas, dtype=float)
        self.v_d = np.zeros(3)
        self.a_d = np.zeros(3)
        self.psi_d = float(psi_meas)
        self.psi_rate = 0.0
        self.initialized = True

    def step(self, v_cmd: np.ndarray, psi_rate_cmd: float, p_meas: np.ndarray, psi_meas: float, dt: float):
        """Advances the reference by dt. Returns (p_d, v_d, a_d, psi_d, j_d, psi_rate_d)."""
        if not self.initialized:
            self.reset(p_meas, psi_meas)
        P = self.p
        alpha = dt / (P.tau_v + dt)
        v_new = self.v_d + alpha * (np.asarray(v_cmd, float) - self.v_d)
        a = (v_new - self.v_d) / dt
        n = np.linalg.norm(a[:2])
        if n > P.a_max_xy:
            a[:2] *= P.a_max_xy / n
        a[2] = np.clip(a[2], -P.a_max_z, P.a_max_z)
        self.v_d = self.v_d + a * dt
        self.a_d = a
        self.p_d = self.p_d + self.v_d * dt
        d = self.p_d - p_meas
        n = np.linalg.norm(d)
        if n > P.leash:
            self.p_d = p_meas + d * (P.leash / n)
        self.psi_rate = self.psi_rate + alpha * (psi_rate_cmd - self.psi_rate)
        self.psi_d = wrap(self.psi_d + self.psi_rate * dt)
        dpsi = wrap(self.psi_d - psi_meas)
        if abs(dpsi) > P.yaw_leash:
            self.psi_d = wrap(psi_meas + np.sign(dpsi) * P.yaw_leash)
        return self.p_d.copy(), self.v_d.copy(), self.a_d.copy(), self.psi_d, np.zeros(3), self.psi_rate
