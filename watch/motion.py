"""Cheap motion gate: OpenCV MOG2 background subtraction on a small (480 px) colour copy of the frame.

Output: motion regions in full-resolution pixels, merged and padded, so the object detector only runs where
something moved. Shadows are ignored (MOG2 marks them 127; we keep only 255). Excluded zones are masked out before
anything is counted.
"""
from __future__ import annotations

import cv2
import numpy as np


class MotionGate:
    def __init__(self, work_width: int = 480, min_area_frac: float = 0.0008, warmup_frames: int = 10,
                 history: int = 300, var_threshold: float = 25.0, max_changed_frac: float = 0.5):
        self.work_width = work_width
        self.min_area_frac = min_area_frac
        self.warmup = warmup_frames
        self.max_changed_frac = max_changed_frac  # more than this changed at once = light change / camera bump
        self._bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=True)
        self._n = 0
        self._mask_small = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.last_changed_frac = 0.0

    def set_mask(self, include_mask_full: np.ndarray | None):
        """uint8 mask at full resolution, 255 = watched, 0 = excluded (neighbour's yard, street)."""
        self._mask_full = include_mask_full
        self._mask_small = None

    def regions(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        H, W = frame.shape[:2]
        s = self.work_width / W
        small = cv2.resize(frame, (self.work_width, max(1, int(round(H * s)))), interpolation=cv2.INTER_AREA)
        fg = self._bg.apply(cv2.GaussianBlur(small, (5, 5), 0))  # colour: a red thing on green grass has ~ the same grey
        self._n += 1
        if self._n <= self.warmup:
            return []
        fg = np.where(fg == 255, 255, 0).astype(np.uint8)
        mf = getattr(self, "_mask_full", None)
        if mf is not None:
            if self._mask_small is None or self._mask_small.shape != fg.shape:
                self._mask_small = cv2.resize(mf, (fg.shape[1], fg.shape[0]), interpolation=cv2.INTER_NEAREST)
            fg = cv2.bitwise_and(fg, self._mask_small)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel)
        fg = cv2.dilate(fg, self._kernel, iterations=2)
        self.last_changed_frac = float(np.count_nonzero(fg)) / fg.size
        if self.last_changed_frac > self.max_changed_frac:
            return []
        n, _, stats, _ = cv2.connectedComponentsWithStats(fg)
        min_area = self.min_area_frac * fg.size
        boxes = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a >= min_area:
                boxes.append((int(x / s), int(y / s), int((x + w) / s), int((y + h) / s)))
        return merge_boxes(boxes, gap=int(0.03 * W))


def merge_boxes(boxes, gap: int = 0):
    """Union boxes that overlap or sit within `gap` px of each other, until stable."""
    boxes = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        while boxes:
            a = boxes.pop()
            i = 0
            while i < len(boxes):
                b = boxes[i]
                if a[0] - gap <= b[2] and b[0] - gap <= a[2] and a[1] - gap <= b[3] and b[1] - gap <= a[3]:
                    a = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    boxes.pop(i)
                    changed = True
                else:
                    i += 1
            out.append(a)
        boxes = out
    return [tuple(b) for b in boxes]


def crop_for_detector(region, frame_size, min_side: int = 320, pad_frac: float = 0.25):
    """A square-ish crop around a motion region, padded, at least min_side px, clipped to the frame."""
    W, H = frame_size
    x0, y0, x1, y1 = region
    w, h = x1 - x0, y1 - y0
    side = max(min_side, int(max(w, h) * (1 + 2 * pad_frac)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    nx0, ny0 = int(cx - side / 2), int(cy - side / 2)
    nx0, ny0 = min(max(nx0, 0), max(W - side, 0)), min(max(ny0, 0), max(H - side, 0))
    return nx0, ny0, min(nx0 + side, W), min(ny0 + side, H)
