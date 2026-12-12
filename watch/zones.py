"""Zones: polygons in normalised image coordinates (0-1), so they survive a resolution change.

    {"name": "neighbour", "kind": "exclude", "points": [[0.0, 0.0], [0.3, 0.0], [0.3, 0.5], [0.0, 0.5]]}
    {"name": "yard",      "kind": "include", "points": [...]}

Rules: with no include zone the whole frame is watched; with one or more, only inside them. Exclude zones always
win. Excluded pixels are (1) masked before motion detection, (2) used to drop detections whose foot point falls in
them, and (3) blacked out in every stored snapshot, so the neighbour's yard never lands on disk.
"""
from __future__ import annotations

import cv2
import numpy as np


def _poly(z, size):
    w, h = size
    return np.array([[p[0] * w, p[1] * h] for p in z["points"]], np.int32)


def watch_mask(zones: list[dict], size) -> np.ndarray | None:
    """uint8 full-resolution mask, 255 = watched. None when there are no zones (watch everything)."""
    if not zones:
        return None
    w, h = size
    inc = [z for z in zones if z.get("kind") == "include" and len(z.get("points", [])) >= 3]
    exc = [z for z in zones if z.get("kind") == "exclude" and len(z.get("points", [])) >= 3]
    if inc:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [_poly(z, size) for z in inc], 255)
    else:
        m = np.full((h, w), 255, np.uint8)
    if exc:
        cv2.fillPoly(m, [_poly(z, size) for z in exc], 0)
    return m


def point_watched(mask: np.ndarray | None, u: float, v: float) -> bool:
    if mask is None:
        return True
    h, w = mask.shape
    x, y = min(max(int(u), 0), w - 1), min(max(int(v), 0), h - 1)
    return bool(mask[y, x])


def redact(frame: np.ndarray, zones: list[dict]) -> np.ndarray:
    """Copy with exclude zones filled black (only exclude zones: include zones are about attention, not privacy)."""
    exc = [z for z in zones or [] if z.get("kind") == "exclude" and len(z.get("points", [])) >= 3]
    if not exc:
        return frame
    out = frame.copy()
    size = (frame.shape[1], frame.shape[0])
    cv2.fillPoly(out, [_poly(z, size) for z in exc], (0, 0, 0))
    return out
