"""A small IoU tracker, so one object walking through the view is one event, not one per frame.

Greedy best-IoU matching within a label (a handful of boxes per frame, so greedy == Hungarian in practice), with a
fallback match on foot-point distance for small fast objects whose boxes stop overlapping at 5 fps. Tracks die after
`max_age_s` unseen. Idea from ByteTrack/SORT; written from scratch.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from .detector import Box, iou


@dataclass
class Track:
    id: int
    box: Box
    first_t: float
    last_t: float
    hits: int = 1
    best_conf: float = 0.0
    evented: bool = False  # an event was already raised for this track
    labels: dict = field(default_factory=dict)
    # (t, box centre u, v, foot u, v) per sighting, newest last (bounded): direction of travel (watch.motion_of)
    path: list = field(default_factory=list)
    event_id: str | None = None  # the event raised for this track
    last_update: float = 0.0  # time of the last live update sent for it

    def add_point(self, t: float, b: Box, keep: int = 40) -> None:
        self.path.append((t, (b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0, b.foot[0], b.foot[1]))
        del self.path[:-keep]

    @property
    def label(self) -> str:
        return max(self.labels, key=self.labels.get) if self.labels else self.box.label


class Tracker:
    def __init__(self, max_age_s: float = 3.0, min_iou: float = 0.2, max_jump_frac: float = 1.5):
        self.max_age_s, self.min_iou, self.max_jump_frac = max_age_s, min_iou, max_jump_frac
        self.tracks: list[Track] = []
        self.ended: list[Track] = []  # tracks dropped by the last update (unseen > max_age_s)
        self._ids = itertools.count(1)

    def update(self, boxes: list[Box], t: float) -> list[Track]:
        self.ended = [tr for tr in self.tracks if t - tr.last_t > self.max_age_s]
        self.tracks = [tr for tr in self.tracks if t - tr.last_t <= self.max_age_s]
        pairs = []
        for i, b in enumerate(boxes):
            for j, tr in enumerate(self.tracks):
                if tr.box.label != b.label:
                    continue
                s = iou(tr.box, b)
                if s < self.min_iou:
                    fx, fy = b.foot
                    gx, gy = tr.box.foot
                    size = max(tr.box.x1 - tr.box.x0, tr.box.y1 - tr.box.y0, 1.0)
                    d = math.hypot(fx - gx, fy - gy) / size
                    if d > self.max_jump_frac:
                        continue
                    s = 0.1 * (1 - d / self.max_jump_frac)
                pairs.append((s, i, j))
        pairs.sort(reverse=True)
        used_b, used_t, seen = set(), set(), []
        for s, i, j in pairs:
            if i in used_b or j in used_t:
                continue
            used_b.add(i)
            used_t.add(j)
            tr = self.tracks[j]
            tr.box, tr.last_t, tr.hits = boxes[i], t, tr.hits + 1
            tr.best_conf = max(tr.best_conf, boxes[i].confidence)
            tr.labels[boxes[i].label] = tr.labels.get(boxes[i].label, 0) + 1
            tr.add_point(t, boxes[i])
            seen.append(tr)
        for i, b in enumerate(boxes):
            if i not in used_b:
                tr = Track(next(self._ids), b, t, t, best_conf=b.confidence, labels={b.label: 1})
                tr.add_point(t, b)
                self.tracks.append(tr)
                seen.append(tr)
        return seen
