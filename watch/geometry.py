"""Camera -> ground plane geometry.

Two calibration models, both map a full-resolution image pixel to a ground point (x, y) in the robot's map frame:

* ``HomographyCal``: a 3x3 homography pixel -> ground xy. Made from 4+ clicked floor points (manual calibration).
* ``PinholeCal``: a pinhole camera (fx = fy = f, principal point at the image centre, no distortion) with a pose in
  the map frame. Made from AprilTag sightings on the robot (automatic calibration). A pixel ray is cut with the plane
  z = ground_z.

Both only work for things that stand on the ground: the bottom-centre of a detection box is taken as the foot point.
Anything above the ground (a bird on a fence, a face in a window) maps to the wrong place, usually farther away.

Frames: map frame "M" is the robot's world frame, z up. Rotations are right-handed. OpenCV camera convention
(x right, y down, z forward).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np


# ---------------------------------------------------------------- small frame helpers

def rz(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class Pose4:
    """4-DOF transform (gravity aligned): p_out = Rz(yaw) @ p_in + (x, y, z)."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0

    def apply(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        return p @ rz(self.yaw).T + np.array([self.x, self.y, self.z])

    def inverse(self) -> "Pose4":
        t = -rz(-self.yaw) @ np.array([self.x, self.y, self.z])
        return Pose4(float(t[0]), float(t[1]), float(t[2]), -self.yaw)

    @classmethod
    def from_dict(cls, d) -> "Pose4 | None":
        if not d:
            return None
        return cls(float(d.get("x", 0)), float(d.get("y", 0)), float(d.get("z", 0) or 0), float(d.get("yaw", 0)))


# ---------------------------------------------------------------- calibration models

@dataclass
class HomographyCal:
    H: list  # 3x3, pixel (u, v, 1) -> ground (x, y, w)
    image_size: tuple  # (w, h) the pixels refer to
    frame: str = "M"
    map_name: str | None = None
    residual_m: float | None = None  # leave-one-out RMS on the clicked points (None with exactly 4)
    n: int = 0
    method: str = "manual"
    points: list = field(default_factory=list)  # [[u, v, x, y], ...]

    kind = "homography"

    def pixel_to_ground(self, u: float, v: float) -> tuple[float, float] | None:
        p = np.asarray(self.H, float) @ np.array([u, v, 1.0])
        if abs(p[2]) < 1e-12:
            return None
        if self.points:  # beyond the horizon the scale flips sign: no ground point there
            q = np.asarray(self.H, float) @ np.array([self.points[0][0], self.points[0][1], 1.0])
            if np.sign(q[2]) != np.sign(p[2]):
                return None
        return float(p[0] / p[2]), float(p[1] / p[2])

    def ground_to_pixel(self, x: float, y: float) -> tuple[float, float] | None:
        p = np.linalg.inv(np.asarray(self.H, float)) @ np.array([x, y, 1.0])
        if p[2] <= 1e-12:
            return None
        return float(p[0] / p[2]), float(p[1] / p[2])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = self.kind
        return d


@dataclass
class PinholeCal:
    f: float  # focal length in px (full resolution)
    rvec: list  # world (M) -> camera rotation (Rodrigues)
    tvec: list  # world (M) -> camera translation
    image_size: tuple  # (w, h)
    ground_z: float = 0.0
    frame: str = "M"
    map_name: str | None = None
    residual_px: float | None = None  # RMS reprojection of the tag corners
    residual_m: float | None = None  # RMS tag-centre error on its own plane (metres)
    n: int = 0  # sightings used
    method: str = "tag"
    corner_shift: int = 0  # which cyclic corner order fitted best (0 = as printed)
    extra: dict = field(default_factory=dict)

    kind = "pinhole"

    @property
    def K(self) -> np.ndarray:
        w, h = self.image_size
        return np.array([[self.f, 0, w / 2.0], [0, self.f, h / 2.0], [0, 0, 1.0]])

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(np.asarray(self.rvec, float).reshape(3, 1))[0]

    @property
    def center(self) -> np.ndarray:
        """Camera centre in M."""
        return (-self.R.T @ np.asarray(self.tvec, float).reshape(3)).reshape(3)

    def ray(self, u: float, v: float) -> np.ndarray:
        d = np.linalg.inv(self.K) @ np.array([u, v, 1.0])
        return self.R.T @ d

    def pixel_to_plane(self, u: float, v: float, z: float) -> tuple[float, float] | None:
        c, d = self.center, self.ray(u, v)
        if abs(d[2]) < 1e-9:
            return None
        s = (z - c[2]) / d[2]
        if s <= 0:  # above the horizon
            return None
        p = c + s * d
        return float(p[0]), float(p[1])

    def pixel_to_ground(self, u: float, v: float) -> tuple[float, float] | None:
        return self.pixel_to_plane(u, v, self.ground_z)

    def project(self, pts) -> np.ndarray:
        pts = np.asarray(pts, float).reshape(-1, 3)
        px, _ = cv2.projectPoints(pts, np.asarray(self.rvec, float), np.asarray(self.tvec, float), self.K, None)
        return px.reshape(-1, 2)

    def ground_to_pixel(self, x: float, y: float) -> tuple[float, float] | None:
        p = np.array([x, y, self.ground_z])
        cam = self.R @ p + np.asarray(self.tvec, float).reshape(3)
        if cam[2] <= 0:
            return None
        u, v = self.project(p)[0]
        return float(u), float(v)

    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.image_size[0] / 2.0 / self.f))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = self.kind
        d["camera_center"] = [round(float(a), 4) for a in self.center]
        d["hfov_deg"] = round(self.hfov_deg(), 2)
        return d


def cal_from_dict(d: dict | None):
    if not d:
        return None
    d = dict(d)
    kind = d.pop("kind", None)
    d.pop("camera_center", None)
    d.pop("hfov_deg", None)
    if kind == "homography":
        d["image_size"] = tuple(d["image_size"])
        return HomographyCal(**d)
    if kind == "pinhole":
        d["image_size"] = tuple(d["image_size"])
        return PinholeCal(**d)
    raise ValueError(f"unknown calibration kind {kind!r}")


# ---------------------------------------------------------------- manual (clicked points)

def solve_homography(points, image_size, frame="M", map_name=None) -> HomographyCal:
    """points: [[u, v, x, y], ...] with u, v in full-resolution pixels and x, y metres. Needs 4+ points, not 3 on
    a line. residual_m = leave-one-out RMS (each point predicted from a fit to the others), None with 4 points."""
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 4 or len(pts) < 4:
        raise ValueError("need 4 or more points [u, v, x, y]")
    H, _ = cv2.findHomography(pts[:, :2], pts[:, 2:], 0)
    if H is None:
        raise ValueError("degenerate points (3 on a line?)")
    res = None
    if len(pts) >= 5:
        errs = []
        for i in range(len(pts)):
            rest = np.delete(pts, i, axis=0)
            Hi, _ = cv2.findHomography(rest[:, :2], rest[:, 2:], 0)
            if Hi is None:
                continue
            p = Hi @ np.array([pts[i, 0], pts[i, 1], 1.0])
            errs.append(np.hypot(p[0] / p[2] - pts[i, 2], p[1] / p[2] - pts[i, 3]))
        res = float(np.sqrt(np.mean(np.square(errs)))) if errs else None
    return HomographyCal(H=H.tolist(), image_size=tuple(image_size), frame=frame, map_name=map_name,
                         residual_m=res, n=len(pts), points=pts.tolist())


# ---------------------------------------------------------------- automatic (tag on the robot)

@dataclass
class TagMount:
    """Where the tag sits on the robot, in the robot's body frame (x forward, y left, z up, origin = the pose the
    hub reports). The tag lies flat, its printed top edge toward +x. size = black-square edge in metres.
    Go2 defaults: 120 mm tag (go2scan/tag), centre on the back; dz is UNVERIFIED (measure it)."""
    size: float = 0.120
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.09

    def corners_body(self) -> np.ndarray:
        s = self.size / 2.0
        # printed order: top-left, top-right, bottom-right, bottom-left; top = +x (head), left = +y
        return np.array([[s, s, 0], [s, -s, 0], [-s, -s, 0], [-s, s, 0]], float) + [self.dx, self.dy, self.dz]


def tag_corners_world(pose_M: Pose4, mount: TagMount) -> np.ndarray:
    """4x3 tag corners in M for a robot body pose (in M)."""
    return pose_M.apply(mount.corners_body())


def _pnp_rms(obj, img, f, size):
    w, h = size
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return math.inf, None, None
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    if not math.isfinite(rms):
        return math.inf, None, None
    return rms, rvec, tvec


def solve_pinhole(world_pts, img_pts, image_size, f_known: float | None = None):
    """Pose (and focal length unless f_known) from 3D<->2D pairs. Focal search: log grid from HFOV 150 to 15 deg,
    then golden-section refine on reprojection RMS. Returns (f, rvec, tvec, rms_px)."""
    obj = np.ascontiguousarray(np.asarray(world_pts, float).reshape(-1, 3))
    img = np.ascontiguousarray(np.asarray(img_pts, float).reshape(-1, 2))
    if len(obj) < 6:
        raise ValueError("need 6 or more point pairs")
    w = image_size[0]
    if f_known:
        rms, rvec, tvec = _pnp_rms(obj, img, f_known, image_size)
        return float(f_known), rvec, tvec, rms
    fmin, fmax = w / 2 / math.tan(math.radians(75)), w / 2 / math.tan(math.radians(7.5))
    grid = np.geomspace(fmin, fmax, 48)
    scores = [_pnp_rms(obj, img, f, image_size)[0] for f in grid]
    i = int(np.argmin(scores))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = _pnp_rms(obj, img, c, image_size)[0], _pnp_rms(obj, img, d, image_size)[0]
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = _pnp_rms(obj, img, c, image_size)[0]
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = _pnp_rms(obj, img, d, image_size)[0]
    f = (a + b) / 2
    rms, rvec, tvec = _pnp_rms(obj, img, f, image_size)
    return float(f), rvec, tvec, rms


@dataclass
class TagSample:
    corners_px: list  # 4x2, full resolution, detector order
    pose_M: tuple  # (x, y, z, yaw) robot body pose in M at the frame time
    ground_z: float  # ground height in M under the robot
    t: float = 0.0


def solve_from_tags(samples: list[TagSample], mount: TagMount, image_size, f_known: float | None = None,
                    frame="M", map_name=None, try_shifts: bool = True) -> PinholeCal:
    """Automatic calibration from tag sightings. Tries the 4 cyclic corner orders (a tag mounted turned by 90 deg,
    or a detector whose corner 0 differs from the printed top-left) and keeps the best. Outliers (> 3x median
    per-sighting error) are dropped once and the solve repeated."""
    if len(samples) < 8:
        raise ValueError(f"need 8 or more tag sightings, have {len(samples)}")
    shifts = range(4) if try_shifts else (0,)
    best = None
    for k in shifts:
        img = np.concatenate([np.roll(np.asarray(s.corners_px, float), -k, axis=0) for s in samples])
        obj = np.concatenate([tag_corners_world(Pose4(*s.pose_M), mount) for s in samples])
        f, rvec, tvec, rms = solve_pinhole(obj, img, image_size, f_known)
        if best is None or rms < best[4]:
            best = (k, f, rvec, tvec, rms)
    k, f, rvec, tvec, rms = best
    used = list(samples)
    # one outlier pass
    cal = PinholeCal(f=f, rvec=rvec.reshape(3).tolist(), tvec=tvec.reshape(3).tolist(), image_size=tuple(image_size))
    per = []
    for s in used:
        obj = tag_corners_world(Pose4(*s.pose_M), mount)
        img = np.roll(np.asarray(s.corners_px, float), -k, axis=0)
        per.append(float(np.sqrt(np.mean(np.sum((cal.project(obj) - img) ** 2, axis=1)))))
    med = float(np.median(per))
    keep = [s for s, e in zip(used, per) if e <= max(3 * med, 2.0)]
    dropped = len(used) - len(keep)
    if dropped and len(keep) >= 8:
        img = np.concatenate([np.roll(np.asarray(s.corners_px, float), -k, axis=0) for s in keep])
        obj = np.concatenate([tag_corners_world(Pose4(*s.pose_M), mount) for s in keep])
        f, rvec, tvec, rms = solve_pinhole(obj, img, image_size, f_known)
        used = keep
    else:
        dropped = 0
    gz = float(np.median([s.ground_z for s in used]))
    cal = PinholeCal(f=f, rvec=rvec.reshape(3).tolist(), tvec=tvec.reshape(3).tolist(), image_size=tuple(image_size),
                     ground_z=gz, frame=frame, map_name=map_name, residual_px=round(rms, 3), n=len(used),
                     corner_shift=k)
    # metric residual: tag centre back-projected onto its own plane vs where the pose puts it
    errs = []
    for s in used:
        c_px = np.asarray(s.corners_px, float).mean(axis=0)
        c_w = tag_corners_world(Pose4(*s.pose_M), mount).mean(axis=0)
        p = cal.pixel_to_plane(c_px[0], c_px[1], c_w[2])
        if p is not None:
            errs.append(math.hypot(p[0] - c_w[0], p[1] - c_w[1]))
    cal.residual_m = round(float(np.sqrt(np.mean(np.square(errs)))), 4) if errs else None
    xy = np.array([s.pose_M[:2] for s in used])
    hull = cv2.convexHull(xy.astype(np.float32)) if len(xy) >= 3 else None
    cal.extra = {"dropped": dropped, "coverage_m2": round(float(cv2.contourArea(hull)), 2) if hull is not None else 0.0,
                 "f_known": f_known is not None}
    return cal
