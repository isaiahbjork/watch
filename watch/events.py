"""Events and their local store.

An event: {id, time, ts, camera, label, description, confidence, box [x0, y0, x1, y1] (full-res px), foot [u, v],
ground {x, y, frame, map} | null, track, snapshot (URL path), vision {...} | null, dispatch {...} | null,
motion {entered_from, heading_to, vx_px_s, vy_px_s, speed_px_s, span_s, ground_v?} | null (watch/travel.py),
last_seen {ts, state "moving"|"left", box, foot, ground, motion} once the track was followed after the event}.

Store: <data>/events/events.jsonl (append-only index) + <data>/events/snap/<id>.jpg. Snapshots are the only images
Watch writes; exclude zones are blacked out before writing. Retention: files older than `retention_days` are
deleted on start and every hour. Live frames are never written (no recording).
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Event:
    camera: str
    label: str
    confidence: float
    box: list
    foot: list
    ground: dict | None
    track: int | None = None
    description: str = ""
    vision: dict | None = None
    dispatch: dict | None = None
    motion: dict | None = None  # direction of travel (watch/travel.py); updated while the track lives
    id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    ts: float = field(default_factory=time.time)

    @property
    def time(self) -> str:
        return datetime.fromtimestamp(self.ts, timezone.utc).isoformat(timespec="seconds")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["time"] = self.time
        d["snapshot"] = f"/snapshots/{self.id}.jpg"
        return d


class EventStore:
    def __init__(self, root: Path, retention_days: float = 7.0, keep_in_memory: int = 500):
        self.root = Path(root)
        self.snap = self.root / "snap"
        self.snap.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "events.jsonl"
        self.retention_days = retention_days
        self._lock = threading.Lock()
        self.recent: list[dict] = []
        self.keep = keep_in_memory
        self.prune()
        self._load()

    def _load(self):
        if not self.index.exists():
            return
        latest: dict[str, dict] = {}
        for line in self.index.read_text().splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            latest[d["id"]] = d  # later lines (updates) win
        self.recent = sorted(latest.values(), key=lambda d: d["ts"])[-self.keep:]

    def add(self, ev: Event, snapshot: np.ndarray | None) -> dict:
        if snapshot is not None:
            cv2.imwrite(str(self.snap / f"{ev.id}.jpg"), snapshot, [cv2.IMWRITE_JPEG_QUALITY, 85])
        d = ev.to_dict()
        with self._lock:
            with open(self.index, "a") as f:
                f.write(json.dumps(d) + "\n")
            self.recent.append(d)
            del self.recent[:-self.keep]
        return d

    def update(self, ev_id: str, **fields) -> dict | None:
        with self._lock:
            for d in reversed(self.recent):
                if d["id"] == ev_id:
                    d.update(fields)
                    with open(self.index, "a") as f:
                        f.write(json.dumps(d) + "\n")
                    return d
        return None

    def get(self, ev_id: str) -> dict | None:
        for d in reversed(self.recent):
            if d["id"] == ev_id:
                return d
        return None

    def list(self, limit: int = 100) -> list[dict]:
        return list(reversed(self.recent[-limit:]))

    def prune(self, now: float | None = None) -> int:
        """Delete snapshots and index lines older than retention. Returns files removed."""
        now = time.time() if now is None else now
        cut = now - self.retention_days * 86400
        n = 0
        for p in self.snap.glob("*.jpg"):
            if p.stat().st_mtime < cut:
                p.unlink(missing_ok=True)
                n += 1
        if self.index.exists():
            keep = []
            for line in self.index.read_text().splitlines():
                try:
                    if json.loads(line).get("ts", 0) >= cut:
                        keep.append(line)
                except json.JSONDecodeError:
                    pass
            self.index.write_text("".join(k + "\n" for k in keep))
        with self._lock:
            self.recent = [d for d in self.recent if d.get("ts", 0) >= cut]
        return n
