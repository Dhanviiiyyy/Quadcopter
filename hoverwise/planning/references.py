"""Reference trajectories for the feedback-control experiments.

Mission chains phases into a surveillance reference:
    move   minimum-snap flight, rest to rest, through one or more waypoints
    hover  hold position and yaw
    turn   rotate in place with a quintic yaw profile
Every phase starts and ends at rest, so the chained reference is continuous in position,
velocity, acceleration and jerk.  Yaw either holds a heading or faces a ground point
(e.g. keeps the camera on an anomaly) and comes with its analytic rate for feed-forward.

The second part provides analytic stress-test references (circle, yaw spin, fast climb,
yaw step during cruise, position step).  All references return TrajectoryState from
evaluate(t), so any of them can be passed to the simulation loop.
"""
import numpy as np

from hoverwise.planning.trajectory import MinimumSnapTrajectory, TrajectoryState


# ----------------------------------------------------------------------------
# Surveillance missions built from minimum-snap segments
# ----------------------------------------------------------------------------

def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class Mission:
    """Piecewise reference: a list of phases (move / hover / turn) with absolute start times.

    The builder methods return self, so a mission is written as a chain of calls.
    """

    def __init__(self, start, start_yaw: float = 0.0, speed_scale: float = 1.0):
        self.p = np.asarray(start, dtype=np.float64)
        self.yaw = float(start_yaw)
        self.speed_scale = float(speed_scale)
        self.phases = []
        self.total_time = 0.0

    # ----------------------------------------------------------- builders
    def _add(self, phase):
        phase["t0"] = self.total_time
        self.total_time += phase["T"]
        self.phases.append(phase)
        return self

    def move(self, waypoints, speed: float, yaw_mode: str = "hold", face_point=None):
        wps = np.atleast_2d(np.asarray(waypoints, dtype=np.float64))
        traj = MinimumSnapTrajectory(np.vstack([self.p, wps]), average_speed=speed * self.speed_scale)
        phase = dict(kind="move", T=traj.total_time, traj=traj, yaw=self.yaw,
                     yaw_mode=yaw_mode, face=None if face_point is None else np.asarray(face_point, float))
        self.p = wps[-1].copy()
        self._add(phase)
        if yaw_mode == "face":
            self.yaw = self._face_yaw(self.p, phase["face"])
        return self

    def follow(self, traj, end=None, yaw_mode: str = "hold", face_point=None):
        """Append an already-built trajectory (e.g. from planning.pipeline.build_safe_trajectory).
        It must start at the current position; the mission continues from its end point."""
        phase = dict(kind="move", T=traj.total_time, traj=traj, yaw=self.yaw,
                     yaw_mode=yaw_mode, face=None if face_point is None else np.asarray(face_point, float))
        self.p = np.asarray(traj.evaluate(traj.total_time).pos if end is None else end, dtype=np.float64).copy()
        self._add(phase)
        if yaw_mode == "face":
            self.yaw = self._face_yaw(self.p, phase["face"])
        return self

    def hover(self, duration: float):
        return self._add(dict(kind="hover", T=float(duration), p=self.p.copy(), yaw=self.yaw))

    def turn(self, duration: float, yaw=None, face_point=None):
        target = self._face_yaw(self.p, np.asarray(face_point, float)) if face_point is not None else float(yaw)
        delta = _wrap(target - self.yaw)
        self._add(dict(kind="turn", T=float(duration) / self.speed_scale, p=self.p.copy(),
                       yaw0=self.yaw, dyaw=delta))
        self.yaw = _wrap(self.yaw + delta)
        return self

    @staticmethod
    def _face_yaw(p, target):
        d = target[:2] - p[:2]
        return float(np.arctan2(d[1], d[0]))

    # ----------------------------------------------------------- evaluation
    def evaluate(self, t: float) -> TrajectoryState:
        """Reference at time t (clamped to [0, total_time])."""
        t = float(t)
        tc = min(max(t, 0.0), self.total_time)
        ph = self.phases[-1]
        for cand in self.phases:
            if tc < cand["t0"] + cand["T"]:
                ph = cand
                break
        tl = tc - ph["t0"]
        z3 = np.zeros(3)

        if ph["kind"] == "hover":
            return TrajectoryState(t, ph["p"].copy(), z3.copy(), z3.copy(), z3.copy(), ph["yaw"], 0.0)

        if ph["kind"] == "turn":
            tau = np.clip(tl / ph["T"], 0.0, 1.0)
            s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
            s_dot = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / ph["T"]
            return TrajectoryState(t, ph["p"].copy(), z3.copy(), z3.copy(), z3.copy(),
                                   float(_wrap(ph["yaw0"] + ph["dyaw"] * s)), float(ph["dyaw"] * s_dot))

        st = ph["traj"].evaluate(tl)
        if ph["yaw_mode"] == "face":
            d = ph["face"][:2] - st.pos[:2]
            yaw = float(np.arctan2(d[1], d[0]))
            # d = face - p, so d_dot = -v  ->  psi_dot = (dx*ddy - dy*ddx)/|d|^2
            yaw_rate = float((-d[0] * st.vel[1] + d[1] * st.vel[0]) / max(d @ d, 1e-6))
        else:
            yaw, yaw_rate = ph["yaw"], 0.0
        return TrajectoryState(t, st.pos, st.vel, st.acc, st.jerk, yaw, yaw_rate)


# ---------------------------------------------------------------------------
# Missions used by the feedback-control experiments
# ---------------------------------------------------------------------------
def surveillance_mission(speed_scale: float = 1.0) -> Mission:
    """Reference for Experiments 1 and 3: takeoff, hover, straight leg, turn, climbing
    leg, inspection arc that keeps the camera on an anomaly, return, landing."""
    anomaly = np.array([3.0, 5.0, 0.0])
    m = Mission([0.0, 0.0, 0.0], 0.0, speed_scale)
    m.move([0.0, 0.0, 3.0], speed=1.0)                       # takeoff
    m.hover(2.0)                                             # hover
    m.move([6.0, 0.0, 3.0], speed=1.4)                       # horizontal leg
    m.hover(1.0)
    m.turn(2.0, yaw=np.pi / 2)                               # turn in place (90 deg)
    m.move([6.0, 5.0, 4.5], speed=1.2)                       # leg with altitude change
    m.turn(2.0, face_point=anomaly)                          # face the anomaly
    m.move([[4.5, 7.6, 4.2], [1.5, 7.6, 4.0], [0.0, 5.0, 3.8], [1.5, 2.4, 3.5]],
           speed=1.0, yaw_mode="face", face_point=anomaly)   # inspection arc (yaw follows target)
    m.hover(1.0)
    m.turn(2.0, yaw=0.0)
    m.move([0.0, 0.0, 3.0], speed=1.2)                       # return to base
    m.hover(1.5)
    m.move([0.0, 0.0, 0.0], speed=0.6)                       # landing
    m.hover(1.5)
    return m


def hover_cruise_mission() -> Mission:
    """Reference for Experiment 2 (disturbances): starts in hover at (0, 0, 3) so only the
    disturbance response is measured; long hover (disturbances start at 6 s), an 8 m
    cruise leg (a step wind persists through it), final hover."""
    m = Mission([0.0, 0.0, 3.0], 0.0)
    m.hover(12.0)                         # 0 - 12 s
    m.move([8.0, 0.0, 3.0], speed=1.6)    # 12 - 17 s
    m.hover(6.0)                          # 17 - 23 s
    return m


def tuning_mission() -> Mission:
    """Reference used only for gain tuning, never for evaluation: a different 3D path
    with climbs, diagonal legs and a yaw turn."""
    m = Mission([0.0, 0.0, 1.0], 0.0)
    m.hover(1.0)
    m.move([3.0, -2.0, 2.5], speed=1.3)
    m.turn(1.5, yaw=-np.pi / 3)
    m.move([[5.0, 1.0, 3.0], [2.0, 3.0, 2.0]], speed=1.3)
    m.hover(1.0)
    m.move([0.0, 0.0, 1.0], speed=1.3)
    m.hover(2.0)
    return m


# ----------------------------------------------------------------------------
# Analytic references for stress tests
# ----------------------------------------------------------------------------
# FunctionReference wraps a smooth p(t) (and psi(t)); velocity, acceleration and jerk
# come from central differences (h = 1e-3 s, O(h^2) error).  The controller still sees
# only the current reference values.  StepReference is deliberately infeasible.

def _smoothstep(tau):
    """Quintic 0->1 with zero first/second derivative at both ends."""
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


class FunctionReference:
    """Reference from analytic functions pos_fn(t) and yaw_fn(t), differentiated numerically."""

    def __init__(self, pos_fn, total_time: float, yaw_fn=None, h: float = 1e-3, yaw_rate_fn=None):
        self.pos_fn, self.total_time, self.h = pos_fn, float(total_time), h
        self.yaw_fn = yaw_fn if yaw_fn is not None else (lambda t: 0.0)
        self.yaw_rate_fn = yaw_rate_fn     # optional explicit yaw rate (e.g. 0 for a step command)

    def _p(self, t):
        return np.asarray(self.pos_fn(min(max(t, 0.0), self.total_time)), dtype=np.float64)

    def evaluate(self, t: float) -> TrajectoryState:
        h, p = self.h, self._p
        p0, pp, pm, pp2, pm2 = p(t), p(t + h), p(t - h), p(t + 2 * h), p(t - 2 * h)
        vel = (pp - pm) / (2 * h)
        acc = (pp - 2 * p0 + pm) / h ** 2
        jerk = (pp2 - 2 * pp + 2 * pm - pm2) / (2 * h ** 3)
        y = lambda s: float(self.yaw_fn(min(max(s, 0.0), self.total_time)))
        if self.yaw_rate_fn is not None:
            yaw_rate = float(self.yaw_rate_fn(t))
        else:
            yaw_rate = _wrap(y(t + h) - y(t - h)) / (2 * h)
        return TrajectoryState(t, p0, vel, acc, jerk, float(_wrap(y(t))), float(yaw_rate))


class StepReference:
    """Position steps: p_d jumps to `target` at t_step, with v_d = a_d = 0 (infeasible)."""
    def __init__(self, start, target, t_step: float, total_time: float, yaw: float = 0.0, yaw_after=None):
        self.start, self.target = np.asarray(start, float), np.asarray(target, float)
        self.t_step, self.total_time, self.yaw = t_step, total_time, yaw
        self.yaw_after = yaw if yaw_after is None else yaw_after     # optional simultaneous yaw step

    def evaluate(self, t):
        z = np.zeros(3)
        after = t >= self.t_step
        p = self.target if after else self.start
        return TrajectoryState(t, p.copy(), z, z.copy(), z.copy(),
                               float(_wrap(self.yaw_after if after else self.yaw)), 0.0)


def circle(radius=3.0, speed=3.0, z=3.0, ramp=3.0, laps=2.0, face_centre=False):
    """Circle of given radius; speed ramps smoothly from 0 to `speed` in `ramp` s,
    holds for `laps` laps, then ramps down.  Centripetal acceleration = speed^2 / radius."""
    w = speed / radius
    t_cruise = laps * 2 * np.pi / w
    T = 2 * ramp + t_cruise

    def phase(t):
        # integral of the smoothly ramped angular rate
        if t < ramp:
            taus = np.linspace(0, t, 200)
            return w * np.trapezoid(_smoothstep(taus / ramp), taus)
        ph_r = w * ramp * 0.5
        if t < ramp + t_cruise:
            return ph_r + w * (t - ramp)
        tt = t - ramp - t_cruise
        taus = np.linspace(0, tt, 200)
        return ph_r + w * t_cruise + w * np.trapezoid(1 - _smoothstep(taus / ramp), taus)

    pos = lambda t: np.array([radius * np.cos(phase(t)) - radius, radius * np.sin(phase(t)), z])
    yaw = (lambda t: phase(t) + np.pi) if face_centre else None    # camera on the circle centre
    return FunctionReference(pos, T, yaw), dict(radius=radius, speed=speed, a_centripetal=speed ** 2 / radius)


def yaw_spin(rate=2.0, turns=2.0, z=3.0, ramp=1.5):
    """Hover at (0, 0, z) while the yaw reference spins `turns` full turns at `rate` rad/s
    (crossing +-180 deg)."""
    t_spin = turns * 2 * np.pi / rate
    T = 2 * ramp + t_spin + 3.0

    def yaw(t):
        if t < ramp:
            taus = np.linspace(0, t, 200)
            return rate * np.trapezoid(_smoothstep(taus / ramp), taus)
        y0 = rate * ramp * 0.5
        if t < ramp + t_spin:
            return y0 + rate * (t - ramp)
        tt = min(t - ramp - t_spin, ramp)
        taus = np.linspace(0, tt, 200)
        return y0 + rate * t_spin + rate * np.trapezoid(1 - _smoothstep(taus / ramp), taus)

    return FunctionReference(lambda t: np.array([0.0, 0.0, z]), T, yaw)


def fast_climb(height=8.0, duration=1.5, z0=1.0, hold=4.0):
    """Rest-to-rest quintic climb, peak acceleration 5.77 * height / duration^2 (meant to
    exceed the controller's acceleration limits)."""
    pos = lambda t: np.array([0.0, 0.0, z0 + height * _smoothstep(t / duration)])
    return FunctionReference(pos, duration + hold), dict(peak_accel=5.7735 * height / duration ** 2)


def yaw_step_cruise(speed=2.0, length=14.0, t_step=3.0, yaw_step=np.deg2rad(170.0), z=3.0):
    """Straight cruise along +x (smooth speed ramp); the yaw reference jumps by
    `yaw_step` at t_step (an infeasible, discontinuous yaw command)."""
    ramp = 2.0
    T = length / speed + ramp

    def x_of(t):
        taus = np.linspace(0, t, 300)
        return speed * np.trapezoid(_smoothstep(taus / ramp) * (1 - _smoothstep((taus - (T - ramp)) / ramp)), taus)

    pos = lambda t: np.array([x_of(t), 0.0, z])
    yaw = lambda t: yaw_step if t >= t_step else 0.0
    # a step command carries no rate feed-forward (a planner would not send a rate spike)
    return FunctionReference(pos, T, yaw, yaw_rate_fn=lambda t: 0.0)
