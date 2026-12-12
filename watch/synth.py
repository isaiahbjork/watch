"""Synthetic scenes for tests and demos: a procedural yard (no real imagery), a pinhole camera with a known pose, a
box robot wearing tag36h11 id 0, and pasted sprites standing on the ground. Nothing here comes from a real camera.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .geometry import PinholeCal, Pose4, TagMount, tag_corners_world
from .tags import tag_image


def look_at(cam_pos, target, image_size, hfov_deg) -> PinholeCal:
    w, _ = image_size
    f = w / 2 / math.tan(math.radians(hfov_deg) / 2)
    c = np.asarray(cam_pos, float)
    z = np.asarray(target, float) - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows: camera axes in world
    rvec = cv2.Rodrigues(R)[0].reshape(3)
    tvec = -R @ c
    return PinholeCal(f=f, rvec=rvec.tolist(), tvec=tvec.tolist(), image_size=tuple(image_size), ground_z=0.0)


class Yard:
    """Ground texture over [x0, x1] x [y0, y1] at res m/px, rendered through the true camera."""

    def __init__(self, cam: PinholeCal, x0=-2.0, x1=14.0, y0=-6.0, y1=10.0, res=0.02, seed=1):
        self.cam, self.res, self.x0, self.y0 = cam, res, x0, y0
        rng = np.random.default_rng(seed)
        W, H = int((x1 - x0) / res), int((y1 - y0) / res)
        noise = cv2.resize(rng.random((H // 20 + 1, W // 20 + 1)).astype(np.float32), (W, H))
        fine = rng.random((H, W)).astype(np.float32)
        g = 0.55 * noise + 0.15 * fine
        tex = np.zeros((H, W, 3), np.uint8)
        tex[..., 0] = (40 + 40 * g).astype(np.uint8)
        tex[..., 1] = (90 + 90 * g).astype(np.uint8)
        tex[..., 2] = (50 + 40 * g).astype(np.uint8)
        # a path and a fence line, for texture only
        cv2.line(tex, (0, H // 2), (W - 1, H // 3), (150, 160, 170), 40)
        for i in range(0, W, 60):
            cv2.circle(tex, (i, H - 30), 8, (60, 80, 110), -1)
        self.tex = tex
        # texture pixel -> ground xy
        A = np.array([[res, 0, x0], [0, res, y0], [0, 0, 1.0]])
        # ground xy -> image pixel: H_g = K [r1 r2 t] for z = 0
        K, R, t = cam.K, cam.R, np.asarray(cam.tvec, float).reshape(3)
        Hg = K @ np.column_stack([R[:, 0], R[:, 1], R @ np.array([0, 0, cam.ground_z]) + t])
        self.H = Hg @ A
        w, h = cam.image_size
        self.bg = cv2.warpPerspective(tex, self.H, (w, h), flags=cv2.INTER_LINEAR, borderValue=(200, 170, 140))

    def frame(self) -> np.ndarray:
        return self.bg.copy()


def _quad(img, cam: PinholeCal, pts3, color):
    px = cam.project(pts3)
    cv2.fillConvexPoly(img, np.round(px * 16).astype(np.int32), color, lineType=cv2.LINE_AA, shift=4)


def draw_robot(img, cam: PinholeCal, pose_M: Pose4, mount: TagMount, body=(0.70, 0.31, 0.27), tag_px=160):
    """A grey box body (body origin = pose, box top at the tag height) plus the tag with a white margin."""
    L, Wd, Hh = body
    top = mount.dz
    zs = (top - Hh, top)
    corners = [(sx * L / 2, sy * Wd / 2) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    def w(pts):
        return pose_M.apply(np.array(pts, float))
    for i in range(4):  # sides
        a, b = corners[i], corners[(i + 1) % 4]
        _quad(img, cam, w([[a[0], a[1], zs[0]], [b[0], b[1], zs[0]], [b[0], b[1], zs[1]], [a[0], a[1], zs[1]]]),
              (90 + 20 * i, 90 + 20 * i, 95 + 20 * i))
    _quad(img, cam, w([[c[0], c[1], zs[1]] for c in corners]), (130, 130, 135))
    # paper (white margin 1 cell = size/8 each side, more on the HEAD side like the print)
    m = TagMount(size=mount.size * 1.5, dx=mount.dx, dy=mount.dy, dz=mount.dz + 0.001)
    _quad(img, cam, tag_corners_world(pose_M, m), (245, 245, 245))
    # tag: warp the black square into its 4 corners
    tag = tag_image(0, tag_px)
    dst = cam.project(tag_corners_world(pose_M, TagMount(mount.size, mount.dx, mount.dy, mount.dz + 0.002)))
    src = np.array([[0, 0], [tag_px, 0], [tag_px, tag_px], [0, tag_px]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    h, wd = img.shape[:2]
    warped = cv2.warpPerspective(cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR), Hm, (wd, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((tag_px, tag_px), 255, np.uint8), Hm, (wd, h), flags=cv2.INTER_LINEAR)
    sel = mask > 127
    img[sel] = warped[sel]
    return dst


def paste_on_ground(img, cam: PinholeCal, sprite_bgr, x: float, y: float, height_m: float):
    """Paste a sprite as a billboard standing at ground point (x, y): bottom-centre on the ground point, scaled so
    it is height_m tall at that distance. Returns the box (x0, y0, x1, y1) in px."""
    foot = cam.ground_to_pixel(x, y)
    head = cam.project([[x, y, cam.ground_z + height_m]])[0]
    hpx = max(4, int(round(foot[1] - head[1])))
    wpx = max(4, int(round(hpx * sprite_bgr.shape[1] / sprite_bgr.shape[0])))
    s = cv2.resize(sprite_bgr, (wpx, hpx), interpolation=cv2.INTER_AREA)
    x0, y0 = int(round(foot[0] - wpx / 2)), int(round(foot[1] - hpx))
    H, W = img.shape[:2]
    ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x0 + wpx, W), min(y0 + hpx, H)
    if ax1 > ax0 and ay1 > ay0:
        img[ay0:ay1, ax0:ax1] = s[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    return (x0, y0, x0 + wpx, y0 + hpx)


def default_camera(image_size=(1920, 1080)) -> PinholeCal:
    """A camera in an upstairs side window: 3.2 m up, looking over a yard ~2-12 m away."""
    return look_at((0.0, -1.0, 3.2), (6.0, 3.0, 0.0), image_size, hfov_deg=78.0)


def walk_path(n=60, seed=0):
    """A lawnmower-ish walk through the yard: (x, y, yaw) in M."""
    rng = np.random.default_rng(seed)
    pts = []
    rows = [1.0, 3.0, 5.0, 7.0]
    for i, y in enumerate(rows):
        xs = np.linspace(3.0, 10.0, n // len(rows))
        if i % 2:
            xs = xs[::-1]
        yaw = 0.0 if i % 2 == 0 else math.pi
        for x in xs:
            pts.append((x + rng.normal(0, 0.05), y + rng.normal(0, 0.05), yaw + rng.normal(0, 0.1)))
    return pts
