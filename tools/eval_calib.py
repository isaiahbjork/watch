"""Synthetic calibration benchmark: render a robot wearing the tag walking a yard, detect the tag in the rendered
frames, add pose noise, solve, and measure the ground-point error against the true camera.

    .venv/bin/python tools/eval_calib.py [--frames 160] [--tag 0.12] [--noise 0.03] [--yaw-noise 0.03] [--hfov 78]

All imagery is generated (watch/synth.py). Prints one JSON line.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from watch.geometry import Pose4, TagMount, TagSample, solve_from_tags  # noqa: E402
from watch.synth import Yard, default_camera, draw_robot  # noqa: E402
from watch.tags import TagDetector  # noqa: E402


def detect_roi(det, img, around_px, up=2, pad=60):
    """Tag detection the way the live pipeline does it: full frame first, then a 2x upscaled crop around a
    motion region (here: around the robot's true projection)."""
    d = det.detect(img)
    if d:
        return d[0][1]
    x0, y0 = np.floor(around_px.min(axis=0)).astype(int) - pad
    x1, y1 = np.ceil(around_px.max(axis=0)).astype(int) + pad
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = cv2.resize(img[y0:y1, x0:x1], None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    d = det.detect(crop)
    if not d:
        return None
    return d[0][1] / up + [x0, y0]


def run(frames=160, tag=0.12, noise=0.03, yaw_noise=0.03, hfov=78.0, seed=0, f_known=False):
    rng = np.random.default_rng(seed)
    cam = default_camera()
    if hfov != 78.0:
        from watch.synth import look_at
        cam = look_at((0.0, -1.0, 3.2), (6.0, 3.0, 0.0), (1920, 1080), hfov)
    yard, mount, det = Yard(cam), TagMount(size=tag), TagDetector(0)
    samples, t0 = [], time.time()
    for _ in range(frames):  # random walk positions in the yard, 2-11 m from the camera foot
        x, y, yaw = rng.uniform(2.0, 9.0), rng.uniform(0.0, 7.0), rng.uniform(-math.pi, math.pi)
        img = yard.frame()
        px = draw_robot(img, cam, Pose4(x, y, 0.30, yaw), mount)
        c = detect_roi(det, img, px)
        if c is None:
            continue
        pn = (x + rng.normal(0, noise), y + rng.normal(0, noise), 0.30, yaw + rng.normal(0, yaw_noise))
        samples.append(TagSample(c.tolist(), pn, 0.0))
    t_det = time.time() - t0
    t1 = time.time()
    cal = solve_from_tags(samples, mount, cam.image_size, f_known=cam.f if f_known else None)
    t_solve = time.time() - t1
    errs = []
    for gx in np.linspace(1, 13, 25):
        for gy in np.linspace(-2, 9, 23):
            p = cam.ground_to_pixel(gx, gy)
            if p is None or not (0 <= p[0] < 1920 and 0 <= p[1] < 1080):
                continue
            q = cal.pixel_to_ground(*p)
            if q is not None:
                errs.append((math.hypot(q[0] - gx, q[1] - gy), math.hypot(gx - cam.center[0], gy - cam.center[1])))
    e = np.array(errs)
    near = e[e[:, 1] <= 9.0, 0]
    return {
        "frames": frames, "tag_m": tag, "pose_noise_m": noise, "yaw_noise_rad": yaw_noise, "f_known": f_known,
        "sightings": len(samples), "used": cal.n, "dropped": cal.extra.get("dropped"),
        "coverage_m2": cal.extra.get("coverage_m2"), "corner_shift": cal.corner_shift,
        "f_true": round(cam.f, 1), "f_est": round(cal.f, 1),
        "cam_pos_err_m": round(float(np.linalg.norm(cal.center - cam.center)), 3),
        "residual_px": cal.residual_px, "residual_m": cal.residual_m,
        "ground_rms_m_le9m": round(float(np.sqrt(np.mean(near ** 2))), 3),
        "ground_p95_m_le9m": round(float(np.percentile(near, 95)), 3),
        "ground_rms_m_all": round(float(np.sqrt(np.mean(e[:, 0] ** 2))), 3),
        "ground_max_m_all": round(float(e[:, 0].max()), 3),
        "detect_s": round(t_det, 2), "solve_s": round(t_solve, 2),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=160)
    ap.add_argument("--tag", type=float, default=0.12)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--yaw-noise", type=float, default=0.03)
    ap.add_argument("--hfov", type=float, default=78.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--f-known", action="store_true")
    a = ap.parse_args()
    print(json.dumps(run(a.frames, a.tag, a.noise, a.yaw_noise, a.hfov, a.seed, a.f_known)))
