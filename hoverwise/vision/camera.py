"""
Downward pinhole camera, ground target and synthetic image renderer.

Frames (docs/HOVERWISE_MATHEMATICAL_MODEL.pdf, "Conventions and notation"):
  world {W}: z up;  body {B}: x forward, y left, z up;
  camera {C}: x = image right, y = image down, z = optical axis (OpenCV).
Downward mounting, columns of R_bc in body coordinates:
  x_c = -y_b,  y_c = -x_b,  z_c = -z_b      (vehicle nose at the top of the image)
Pose and projection:
  p_cam = p + R(eta) r_bc,   R_wc = R(eta) R_bc
  P_c = R_wc^T (P_w - p_cam),   u = f_x X_c/Z_c + c_x,   v = f_y Y_c/Z_c + c_y
Virtual (de-rotated) camera {V}: same origin, but level and following only the yaw,
R_wv = R_z(psi) R_bc. Features expressed in {V} do not depend on roll and pitch, which
the vehicle must use to translate.

The target is a red disk (tracked centroid; its area gives depth) with a small blue
marker ahead of it along the target heading (gives relative yaw). Images are rendered
from the TRUE simulated pose with exact projective geometry; the detector only ever
sees these images, never the target position.
"""
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from hoverwise.kinematics import euler_to_rot_matrix, rot_x, rot_y, rot_z


# ----------------------------------------------------------------------------
# Onboard camera model
# ----------------------------------------------------------------------------

def _downward_mount() -> np.ndarray:
    x_c = np.array([0.0, -1.0, 0.0])
    y_c = np.array([-1.0, 0.0, 0.0])
    z_c = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x_c, y_c, z_c])


@dataclass
class CameraIntrinsics:
    """Pinhole intrinsics from resolution and horizontal field of view (square pixels)."""
    width: int = 320
    height: int = 240
    hfov_deg: float = 80.0

    def __post_init__(self):
        self.fx = (self.width / 2.0) / np.tan(np.deg2rad(self.hfov_deg) / 2.0)
        self.fy = self.fx
        self.cx = self.width / 2.0
        self.cy = self.height / 2.0
        self.K = np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])
        self.K_inv = np.linalg.inv(self.K)
        self.vfov_deg = float(np.rad2deg(2.0 * np.arctan(self.cy / self.fy)))


@dataclass
class OnboardCamera:
    """Downward-looking camera rigidly mounted under the quadcopter."""
    intrinsics: CameraIntrinsics = field(default_factory=CameraIntrinsics)
    offset_body: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -0.05]))
    R_bc: np.ndarray = field(default_factory=_downward_mount)
    min_depth: float = 0.1

    # ------------------------------------------------------------------ pose
    def pose(self, p: np.ndarray, eta: np.ndarray):
        """Camera origin and orientation in the world: (p_cam, R_wc)."""
        R = euler_to_rot_matrix(*eta)
        return np.asarray(p, float) + R @ self.offset_body, R @ self.R_bc

    def virtual_pose(self, p: np.ndarray, eta: np.ndarray):
        """Origin and orientation of the level, yaw-following virtual camera."""
        R = euler_to_rot_matrix(*eta)
        return np.asarray(p, float) + R @ self.offset_body, rot_z(eta[2]) @ self.R_bc

    # ------------------------------------------------------------ projection
    def world_to_camera(self, P_w: np.ndarray, p: np.ndarray, eta: np.ndarray) -> np.ndarray:
        """World points (N,3) or (3,) -> camera-frame points."""
        p_cam, R_wc = self.pose(p, eta)
        return (np.atleast_2d(P_w) - p_cam) @ R_wc

    def project(self, P_w: np.ndarray, p: np.ndarray, eta: np.ndarray):
        """World points -> pixels.  Returns (uv (N,2), depth Z_c (N,), in_front (N,))."""
        P_c = self.world_to_camera(P_w, p, eta)
        Z = P_c[:, 2]
        in_front = Z > self.min_depth
        Zs = np.where(in_front, Z, np.nan)
        k = self.intrinsics
        uv = np.column_stack([k.fx * P_c[:, 0] / Zs + k.cx, k.fy * P_c[:, 1] / Zs + k.cy])
        return uv, Z, in_front

    def in_image(self, uv: np.ndarray, margin: float = 0.0) -> np.ndarray:
        k = self.intrinsics
        uv = np.atleast_2d(uv)
        return ((uv[:, 0] >= margin) & (uv[:, 0] <= k.width - 1 - margin) &
                (uv[:, 1] >= margin) & (uv[:, 1] <= k.height - 1 - margin))

    # --------------------------------------------------- normalised coordinates
    def pixel_to_normalized(self, uv: np.ndarray) -> np.ndarray:
        """(u, v) -> (x, y) = ((u - c_x)/f_x, (v - c_y)/f_y)."""
        k = self.intrinsics
        uv = np.atleast_2d(uv).astype(float)
        return np.column_stack([(uv[:, 0] - k.cx) / k.fx, (uv[:, 1] - k.cy) / k.fy])

    def normalized_to_pixel(self, xy: np.ndarray) -> np.ndarray:
        k = self.intrinsics
        xy = np.atleast_2d(xy).astype(float)
        return np.column_stack([k.fx * xy[:, 0] + k.cx, k.fy * xy[:, 1] + k.cy])

    # ---------------------------------------------------------- de-rotation
    def derotation_matrix(self, roll: float, pitch: float) -> np.ndarray:
        """R_vc = R_wv^T R_wc = R_bc^T R_y(theta) R_x(phi) R_bc: maps a bearing in the real
        camera frame to the virtual (level) camera frame. Uses only roll and pitch."""
        return self.R_bc.T @ rot_y(pitch) @ rot_x(roll) @ self.R_bc

    def to_virtual(self, xy_real: np.ndarray, roll: float, pitch: float) -> np.ndarray:
        """Normalised real-image coordinates -> normalised virtual-image coordinates."""
        xy_real = np.atleast_2d(xy_real)
        m = np.column_stack([xy_real, np.ones(len(xy_real))]) @ self.derotation_matrix(roll, pitch).T
        return m[:, :2] / m[:, 2:3]

    def virtual_area_scale(self, xy_real: np.ndarray, roll: float, pitch: float, h: float = 1e-4) -> float:
        """|det d(xy_virtual)/d(xy_real)| at a point: converts a small image area measured in
        the real image into the equivalent area in the virtual image."""
        x0 = np.asarray(xy_real, float).reshape(2)
        f0 = self.to_virtual(x0, roll, pitch)[0]
        J = np.column_stack([(self.to_virtual(x0 + d, roll, pitch)[0] - f0) / h
                             for d in (np.array([h, 0.0]), np.array([0.0, h]))])
        return float(abs(np.linalg.det(J)))

    # -------------------------------------------------- ground-plane homography
    def ground_homography(self, p: np.ndarray, eta: np.ndarray) -> np.ndarray:
        """3x3 H with  [u, v, 1]^T ~ H [X, Y, 1]^T  for points (X, Y, 0) on the ground."""
        p_cam, R_wc = self.pose(p, eta)
        R_cw = R_wc.T
        M = np.column_stack([R_cw[:, 0], R_cw[:, 1], -R_cw @ p_cam])
        return self.intrinsics.K @ M


# ----------------------------------------------------------------------------
# Visual target: red disk + blue heading marker, static or moving on the ground
# ----------------------------------------------------------------------------

@dataclass
class VisualTarget:
    """Flat ground target; position and heading may be functions of time."""
    center_fn: Callable[[float], np.ndarray]                 # t -> (x, y, z) world (z = ground height)
    heading_fn: Callable[[float], float] = lambda t: 0.0     # t -> heading (rad)
    r_main: float = 0.30
    r_marker: float = 0.12
    marker_offset: float = 0.45
    color_main_bgr: tuple = (40, 40, 220)                    # red
    color_marker_bgr: tuple = (225, 120, 25)                 # blue
    n_poly: int = 72

    def center(self, t: float) -> np.ndarray:
        return np.asarray(self.center_fn(t), dtype=np.float64)

    def heading(self, t: float) -> float:
        return float(self.heading_fn(t))

    def velocity(self, t: float, h: float = 1e-3) -> np.ndarray:
        return (self.center(t + h) - self.center(t - h)) / (2 * h)

    def marker_center(self, t: float) -> np.ndarray:
        c, psi = self.center(t), self.heading(t)
        return c + self.marker_offset * np.array([np.cos(psi), np.sin(psi), 0.0])

    def disk_polygon(self, center: np.ndarray, radius: float) -> np.ndarray:
        a = np.linspace(0.0, 2.0 * np.pi, self.n_poly, endpoint=False)
        return np.column_stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a),
                                np.full(self.n_poly, center[2])])


def static_target(xy=(0.0, 0.0), heading=0.0, **kw) -> VisualTarget:
    c = np.array([xy[0], xy[1], 0.0])
    return VisualTarget(center_fn=lambda t: c, heading_fn=lambda t: heading, **kw)


def line_target(start=(0.0, 0.0), velocity=(0.4, 0.0), t_start=0.0, **kw) -> VisualTarget:
    """Target moving in a straight line at constant velocity after t_start; heading = direction."""
    s, v = np.array([*start, 0.0]), np.array([*velocity, 0.0])
    hd = float(np.arctan2(velocity[1], velocity[0]))
    return VisualTarget(center_fn=lambda t: s + v * max(t - t_start, 0.0), heading_fn=lambda t: hd, **kw)


def circle_target(radius=2.0, speed=0.4, centre=(0.0, 0.0), t_start=0.0, **kw) -> VisualTarget:
    """Target driving counter-clockwise on a circle, heading tangent to the path."""
    w = speed / radius

    def phase(t):
        return w * max(t - t_start, 0.0)
    c = np.array([*centre, 0.0])
    return VisualTarget(
        center_fn=lambda t: c + np.array([radius * np.cos(phase(t)), radius * np.sin(phase(t)), 0.0]),
        heading_fn=lambda t: phase(t) + np.pi / 2, **kw)


# ----------------------------------------------------------------------------
# Synthetic image renderer
#   ground (z = 0): textured image warped with H = K [r1 r2 -R_cw p_cam] A
#   target disks: projected point by point and filled
#   optional degradations: pixel noise, brightness, occluder over time windows
# ----------------------------------------------------------------------------

@dataclass
class ImageDegradation:
    pixel_noise_std: float = 0.0          # grey levels (0-255)
    brightness: float = 1.0               # multiplicative
    occlusion_windows: tuple = ()         # ((t0, t1), ...) target hidden by a grey disk


class GroundTexture:
    """Top-down texture of the ground area [x0, x0+size] x [y0, y0+size] metres."""

    def __init__(self, size_m=30.0, ppm=40, origin=(-15.0, -15.0), seed=7):
        self.ppm, self.x0, self.y0, self.size_m = ppm, origin[0], origin[1], size_m
        n = int(size_m * ppm)
        rng = np.random.default_rng(seed)
        base = np.empty((n, n, 3), np.uint8)
        base[:] = (70, 105, 95)                                         # muted grass/soil (BGR)
        noise = cv2.GaussianBlur(rng.normal(0, 18, (n, n)).astype(np.float32), (0, 0), 3)
        img = np.clip(base.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
        for k in range(int(size_m) + 1):                                 # 1 m grid
            c = int(k * ppm)
            cv2.line(img, (c, 0), (c, n - 1), (95, 125, 120), 1)
            cv2.line(img, (0, c), (n - 1, c), (95, 125, 120), 1)
        # distractors (different hues): orange timber pile, dark car, grey structure, yellow tarp
        for (x, y, w, h, col) in [(3.0, 2.0, 1.2, 0.6, (30, 110, 235)), (-4.0, 3.5, 1.8, 0.9, (40, 40, 60)),
                                  (-2.5, -4.0, 1.5, 1.5, (150, 150, 150)), (4.5, -3.0, 0.8, 0.8, (40, 210, 230))]:
            p1, p2 = self.world_to_tex(np.array([[x, y + h], [x + w, y]]))
            cv2.rectangle(img, tuple(int(v) for v in p1), tuple(int(v) for v in p2), col, -1)
        self.image = img
        # texture pixel (col, row) -> world (X, Y):  X = x0 + col/ppm,  Y = y0 + size - row/ppm
        self.A = np.array([[1.0 / ppm, 0.0, self.x0], [0.0, -1.0 / ppm, self.y0 + size_m], [0.0, 0.0, 1.0]])

    def world_to_tex(self, XY: np.ndarray) -> np.ndarray:
        XY = np.atleast_2d(XY)
        return np.column_stack([(XY[:, 0] - self.x0) * self.ppm, (self.y0 + self.size_m - XY[:, 1]) * self.ppm])


class SyntheticCameraRenderer:
    """Renders the onboard BGR image from the true vehicle pose."""
    def __init__(self, camera: OnboardCamera, target: VisualTarget, texture: GroundTexture = None,
                 degradation: ImageDegradation = None, seed: int = 0):
        self.camera, self.target = camera, target
        self.texture = texture if texture is not None else GroundTexture()
        self.deg = degradation if degradation is not None else ImageDegradation()
        self.rng = np.random.default_rng(seed)

    def _occluded(self, t):
        return any(t0 <= t < t1 for t0, t1 in self.deg.occlusion_windows)

    def render(self, t: float, p: np.ndarray, eta: np.ndarray) -> np.ndarray:
        """BGR uint8 image seen by the onboard camera at time t from true pose (p, eta)."""
        k = self.camera.intrinsics
        H = self.camera.ground_homography(p, eta) @ self.texture.A
        img = cv2.warpPerspective(self.texture.image, H, (k.width, k.height), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(90, 90, 90))
        tg = self.target
        for centre, radius, colour in ((tg.center(t), tg.r_main, tg.color_main_bgr),
                                       (tg.marker_center(t), tg.r_marker, tg.color_marker_bgr)):
            uv, _, front = self.camera.project(tg.disk_polygon(centre, radius), p, eta)
            if np.all(front):
                cv2.fillPoly(img, [np.round(uv * 16).astype(np.int32)], colour, lineType=cv2.LINE_AA, shift=4)
        if self._occluded(t):
            uv, _, front = self.camera.project(tg.center(t)[None, :], p, eta)
            if front[0]:
                r_px = int(2.2 * tg.marker_offset * k.fx / max(p[2], 0.5)) + 10
                cv2.circle(img, (int(uv[0, 0]), int(uv[0, 1])), r_px, (175, 175, 175), -1, cv2.LINE_AA)
        if self.deg.brightness != 1.0 or self.deg.pixel_noise_std > 0:
            f = img.astype(np.float32) * self.deg.brightness
            if self.deg.pixel_noise_std > 0:
                f += self.rng.normal(0.0, self.deg.pixel_noise_std, f.shape).astype(np.float32)
            img = np.clip(f, 0, 255).astype(np.uint8)
        return img

    def true_pixel(self, t: float, p: np.ndarray, eta: np.ndarray):
        """Ground truth for evaluation only (never used by control): projection of the target
        centre, and whether any part of the red disk is inside the image."""
        uv, Z, front = self.camera.project(self.target.center(t)[None, :], p, eta)
        poly, _, fr = self.camera.project(self.target.disk_polygon(self.target.center(t), self.target.r_main), p, eta)
        visible = bool(np.all(fr) and np.any(self.camera.in_image(poly)))
        return uv[0], visible
