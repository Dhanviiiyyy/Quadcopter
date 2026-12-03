"""
OpenCV HSV target detection and the image features used by IBVS.

Detection, per BGR frame: 3x3 Gaussian blur -> HSV threshold (red wraps around
H = 0/180) -> morphological opening -> largest connected component above
`min_area_px`. Its centroid (first moments) is (u, v), its pixel count the area;
`partial` marks a blob touching the image border. The blue heading marker is
searched the same way near the main blob. A missing blob gives found = False.

Features (camera.py for the virtual camera):
  x = (u - c_x)/f_x,  y = (v - c_y)/f_y,  (x_v, y_v) = to_virtual(x, y; roll, pitch)
  r_px = sqrt(area/pi) - edge_bias_px,   a_v = pi r_px^2/(f_x f_y) |det J_derot|
  Z_hat = r_main sqrt(pi / a_v)                      (disk of known radius)
  alpha = atan2(y_mv - y_v, x_mv - x_v)              (centre -> heading marker)
  s = (x_v, y_v, Z_hat, alpha),  e = s - s*  (alpha wrapped to [-pi, pi))
s* = (x*, y*, Z*, -pi/2): target centred, marker at the top of the image, i.e.
vehicle yaw equal to the target heading. edge_bias_px = 0.85 is the measured
growth of the segmented blob radius over the geometric disk (pixel sampling,
anti-aliased edge and blur).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from hoverwise.vision.camera import OnboardCamera


# ----------------------------------------------------------------------------
# Target detection (OpenCV colour segmentation)
# ----------------------------------------------------------------------------

@dataclass
class HSVRange:
    lower: tuple
    upper: tuple


RED_RANGES = (HSVRange((0, 120, 70), (8, 255, 255)), HSVRange((170, 120, 70), (180, 255, 255)))
BLUE_RANGES = (HSVRange((95, 120, 70), (125, 255, 255)),)


@dataclass
class BlobDetection:
    found: bool
    u: float = np.nan
    v: float = np.nan
    area_px: float = 0.0
    bbox: tuple = (0, 0, 0, 0)          # x, y, w, h
    partial: bool = False


@dataclass
class TargetObservation:
    main: BlobDetection
    marker: BlobDetection
    n_candidates: int = 0               # number of red components above the size threshold


@dataclass
class ColorTargetDetector:
    main_ranges: tuple = RED_RANGES
    marker_ranges: tuple = BLUE_RANGES
    min_area_px: int = 12
    min_marker_area_px: int = 4
    max_marker_dist_factor: float = 4.0
    blur: int = 3

    def _mask(self, hsv, ranges):
        m = np.zeros(hsv.shape[:2], np.uint8)
        for r in ranges:
            m |= cv2.inRange(hsv, np.array(r.lower, np.uint8), np.array(r.upper, np.uint8))
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    @staticmethod
    def _components(mask, min_area):
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            if a >= min_area:
                out.append((a, cents[i], tuple(int(s) for s in stats[i, :4])))
        return out

    def _blob(self, comp, shape):
        a, c, (x, y, w, h) = comp
        partial = x <= 0 or y <= 0 or x + w >= shape[1] or y + h >= shape[0]
        return BlobDetection(True, float(c[0]), float(c[1]), float(a), (x, y, w, h), bool(partial))

    def detect(self, image_bgr: np.ndarray) -> TargetObservation:
        img = cv2.GaussianBlur(image_bgr, (self.blur, self.blur), 0) if self.blur > 1 else image_bgr
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        comps = self._components(self._mask(hsv, self.main_ranges), self.min_area_px)
        if not comps:
            return TargetObservation(BlobDetection(False), BlobDetection(False), 0)
        main = self._blob(max(comps, key=lambda c: c[0]), img.shape)
        r_px = np.sqrt(main.area_px / np.pi)
        marker = BlobDetection(False)
        mcomps = self._components(self._mask(hsv, self.marker_ranges), self.min_marker_area_px)
        near = [c for c in mcomps if np.hypot(c[1][0] - main.u, c[1][1] - main.v) <= self.max_marker_dist_factor * max(r_px, 3.0)]
        if near:
            marker = self._blob(max(near, key=lambda c: c[0]), img.shape)
        return TargetObservation(main, marker, len(comps))


# ----------------------------------------------------------------------------
# Visual features and visual error
# ----------------------------------------------------------------------------

def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class DesiredFeatures:
    u: float = None             # desired pixel; None -> principal point
    v: float = None
    Z: float = 2.5              # desired depth (camera height above the target, m)
    alpha: float = -np.pi / 2   # desired orientation of the centre->marker vector


@dataclass
class VisualFeatures:
    valid: bool
    u: float = np.nan
    v: float = np.nan
    e_px: np.ndarray = None          # pixel error in the real image (2,)
    e_px_v: np.ndarray = None        # pixel error in the virtual (de-rotated) image (2,)
    xy: np.ndarray = None            # normalised real-image coordinates (2,)
    xy_v: np.ndarray = None          # normalised virtual-image coordinates (2,)
    Z_hat: float = np.nan
    depth_valid: bool = False
    alpha: float = np.nan
    alpha_valid: bool = False
    partial: bool = False
    s: np.ndarray = None             # (x_v, y_v, Z_hat, alpha)
    e: np.ndarray = None             # s - s*
    s_star: np.ndarray = None


class FeatureExtractor:
    def __init__(self, camera: OnboardCamera, target_radius: float, desired: DesiredFeatures = None,
                 edge_bias_px: float = 0.85):
        self.camera, self.r, self.edge_bias_px = camera, target_radius, edge_bias_px
        self.des = desired if desired is not None else DesiredFeatures()
        k = camera.intrinsics
        self.u_star = k.cx if self.des.u is None else self.des.u
        self.v_star = k.cy if self.des.v is None else self.des.v
        self.xy_star = self.camera.pixel_to_normalized([self.u_star, self.v_star])[0]

    def pixel_error(self, u, v) -> np.ndarray:
        return np.array([u - self.u_star, v - self.v_star])

    def extract(self, obs: TargetObservation, roll: float, pitch: float, Z_fallback: float = np.nan) -> VisualFeatures:
        if not obs.main.found:
            return VisualFeatures(False)
        cam, k = self.camera, self.camera.intrinsics
        m = obs.main
        xy = cam.pixel_to_normalized([m.u, m.v])[0]
        xy_v = cam.to_virtual(xy, roll, pitch)[0]
        # depth from the apparent area of a disk of known radius (not trusted if clipped by the border)
        r_px = max(np.sqrt(m.area_px / np.pi) - self.edge_bias_px, 0.5)
        a_v = np.pi * r_px ** 2 / (k.fx * k.fy) * cam.virtual_area_scale(xy, roll, pitch)
        depth_valid = (not m.partial) and a_v > 0
        Z_hat = self.r * np.sqrt(np.pi / a_v) if depth_valid else Z_fallback
        alpha, alpha_valid = np.nan, False
        if obs.marker.found and not obs.marker.partial:
            mv = cam.to_virtual(cam.pixel_to_normalized([obs.marker.u, obs.marker.v])[0], roll, pitch)[0]
            alpha, alpha_valid = float(np.arctan2(mv[1] - xy_v[1], mv[0] - xy_v[0])), True
        s_star = np.array([self.xy_star[0], self.xy_star[1], self.des.Z, self.des.alpha])
        s = np.array([xy_v[0], xy_v[1], Z_hat, alpha])
        e = s - s_star
        e[3] = wrap(e[3]) if alpha_valid else 0.0
        if not np.isfinite(e[2]):
            e[2] = 0.0
        e_px_v = np.array([k.fx * (xy_v[0] - self.xy_star[0]), k.fy * (xy_v[1] - self.xy_star[1])])
        return VisualFeatures(True, m.u, m.v, self.pixel_error(m.u, m.v), e_px_v, xy, xy_v, float(Z_hat),
                              bool(depth_valid), alpha, alpha_valid, m.partial, s, e, s_star)
