"""Camera metadata for the hub (External cameras v1.2 `meta`): where the camera is and what ground it sees.

    pose_M      {x, y, z, yaw, pitch}  camera centre in M, z = height above the ground; yaw rad (0 = +x, CCW);
                                       pitch rad (< 0 = looking down). Pinhole (tag) calibration only.
    footprint_M [[x, y], ...]          ground the camera watches: convex hull of the watched pixels (include zones
                                       minus exclude zones, else the whole frame) projected to the ground, out to
                                       max_range_m from the camera.
    hfov_deg                            from the calibration, else camera.hfov_deg if set
    zones       [{id, name, polygon_M}] each zone polygon projected to the ground (vertices above the horizon or
                                       past max_range_m are pulled in along the image column)
    rules_active
Uncalibrated: only hfov_deg (if configured) and rules_active.
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np


def _r(v, n=3):
    return round(float(v), n)


def _ground(cal, u, v, origin, max_range):
    g = cal.pixel_to_ground(u, v)
    if g is None:
        return None
    if origin is not None and math.hypot(g[0] - origin[0], g[1] - origin[1]) > max_range:
        return None
    return g


def _ground_or_pulled(cal, u, v, H, origin, max_range):
    """Ground point for (u, v); if above the horizon or too far, walk down the column until it is in range."""
    for k in range(0, 41):
        vv = v + (H - v) * k / 40.0
        g = _ground(cal, u, vv, origin, max_range)
        if g is not None:
            return g
    return None


def camera_meta(cal, zones, size, hfov_cfg=None, rules_active=0, max_range_m=25.0, step_px=40) -> dict:
    m: dict = {"rules_active": int(rules_active)}
    if cal is None:
        if hfov_cfg:
            m["hfov_deg"] = _r(hfov_cfg, 1)
        return m
    W, H = size
    origin = None
    if getattr(cal, "kind", "") == "pinhole":
        c = cal.center
        fwd = cal.R.T @ np.array([0.0, 0.0, 1.0])
        m["pose_M"] = {"x": _r(c[0]), "y": _r(c[1]), "z": _r(c[2] - cal.ground_z),
                       "yaw": _r(math.atan2(fwd[1], fwd[0]), 4),
                       "pitch": _r(math.atan2(fwd[2], math.hypot(fwd[0], fwd[1])), 4)}
        m["hfov_deg"] = _r(cal.hfov_deg(), 1)
        origin = (c[0], c[1])
    else:
        if hfov_cfg:
            m["hfov_deg"] = _r(hfov_cfg, 1)
        if getattr(cal, "points", None):  # homography: no camera position; cap the range around the clicked points
            origin = tuple(np.mean(np.asarray(cal.points, float)[:, 2:4], axis=0))
    from .zones import watch_mask
    mask = watch_mask(zones or [], size)
    pts = []
    for v in np.arange(step_px / 2, H, step_px):
        for u in np.arange(step_px / 2, W, step_px):
            if mask is not None and not mask[int(v), int(u)]:
                continue
            g = _ground(cal, u, v, origin, max_range_m)
            if g is not None:
                pts.append(g)
    # plus the outline of the watched area itself (zone edges, frame border), so the hull is not one grid step short
    full = mask if mask is not None else np.full((H, W), 255, np.uint8)
    cnts, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        c = c.reshape(-1, 2)
        for i in range(len(c)):  # vertices + points along each edge
            a, b = c[i], c[(i + 1) % len(c)]
            n = max(1, int(np.hypot(*(b - a)) // step_px))
            for k in range(n):
                u, v = a + (b - a) * k / n
                g = _ground(cal, u, v, origin, max_range_m)
                if g is not None:
                    pts.append(g)
    if len(pts) >= 3:
        hull = cv2.convexHull(np.array(pts, np.float32)).reshape(-1, 2)
        if len(hull) >= 3:
            m["footprint_M"] = [[_r(x), _r(y)] for x, y in hull]
    out = []
    for i, z in enumerate(zones or []):
        poly = []
        for p in z.get("points", []):
            g = _ground_or_pulled(cal, p[0] * W, p[1] * H, H, origin, max_range_m)
            if g is not None:
                poly.append([_r(g[0]), _r(g[1])])
        if len(poly) >= 3:
            name = str(z.get("name") or f"zone {i + 1}")
            zid = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or f"zone-{i + 1}"
            out.append({"id": zid, "name": name, "kind": z.get("kind", "include"), "polygon_M": poly})
    if out:
        m["zones"] = out
    return m
