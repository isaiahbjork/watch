"""Settings: defaults below, overridden by <data>/config.json (written by the UI/API), overridden by CLI flags.
No secrets live here (the Anthropic key is read from its own file at call time; a hub pairing code, if needed, is
read from a file path given here)."""
from __future__ import annotations

import copy
import json
import threading
from pathlib import Path

DEFAULTS: dict = {
    "camera": {
        "name": "Side yard",
        "source": "avf:Razer Kiyo",
        "fps": 30,  # frames read from the camera (= the live feed rate the hub/app see); the camera's max, no cap
        "detect_fps": 4,  # frames the detection pipeline looks at; <= 5 keeps the CPU low
        "stream_width": None,  # width of the live feed (/video.mjpeg, /frame.jpg); None = full source width
        "size": [1920, 1080],  # full-resolution frame size the pipeline works in (calibration pixels refer to it)
        "hfov_deg": None,  # if known, fixes the focal length in the tag solve (much more accurate, see README)
        "warmup_s": 2.0,  # frames ignored after start (auto exposure settling)
    },
    "motion": {"work_width": 480, "min_area_frac": 0.0008, "var_threshold": 25},
    "detector": {
        "kind": "dfine",  # dfine | motion
        "min_confidence": 0.45,
        "threads": 1,
        "labels": ["person", "dog", "cat", "bird", "bicycle", "car", "motorcycle", "truck", "bear", "horse",
                   "sheep", "cow", "backpack", "suitcase", "handbag", "sports ball"],
        "min_hits": 2,  # frames a track must be seen before it becomes an event
        "min_box_px": 12,
        "max_crops": 1,  # detector runs per frame at most (CPU cap); more regions are merged into one crop
        "max_hz": 2.0,  # detector runs per second at most (motion gate still runs every frame)
    },
    "zones": [],  # see watch/zones.py
    "calibration": None,  # HomographyCal / PinholeCal dict (watch/geometry.py)
    "tag": {"id": 0, "size_m": 0.12, "dx": 0.0, "dy": 0.0, "dz": 0.09, "latency_s": 0.15, "max_speed": 0.6,
            "max_yaw_rate": 0.6},
    "vision": {"enabled": False, "min_interval_s": 20, "max_per_hour": 30, "cache_s": 600},
    "events": {"retention_days": 7, "cooldown_s": 30, "track_update_s": 3.0},
    "robot": {
        "kind": "heel",
        "state_url": "",  # hub WS for pose (read-only viewer), e.g. ws://127.0.0.1:8766/ws
        "dispatch_url": "",  # hub WS for tasks (role "watch"); empty = dispatch off
        "role": "watch",  # "watch" needs the hub patch (docs/heel-hub.md); "pilot" works on an unpatched hub
        "code_file": "",  # file holding the hub pairing code, if the hub requires one
        "ignore_radius_m": 1.0,  # detections this close to the robot's own position are the robot: no event
        "register_camera": False,  # POST /cameras/register to the hub (loopback) so its app/cockpit show this camera
    },
    "dispatch": {
        "mode": "manual",  # off | manual (button per event) | auto (armed labels)
        "armed_labels": ["person"],
        "require_claude": True,  # in auto: only when the Claude check says worth_sending (if vision is on)
        "cooldown_s": 120,
    },
    "server": {"host": "127.0.0.1", "port": 8790},
}


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    def __init__(self, path: Path, overrides: dict | None = None):
        self.path = Path(path)
        self._lock = threading.Lock()
        saved = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.data = _merge(_merge(DEFAULTS, saved), overrides or {})

    def __getitem__(self, k):
        return self.data[k]

    def get(self, k, default=None):
        return self.data.get(k, default)

    def update(self, patch: dict, save: bool = True) -> dict:
        with self._lock:
            self.data = _merge(self.data, patch)
            # lists/None replace wholesale (zones, calibration)
            for k in ("zones", "calibration"):
                if k in patch:
                    self.data[k] = copy.deepcopy(patch[k])
            if save:
                self.save()
            return self.data

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.path)

    # cameras (one Watch, many cameras) -------------------------------------------------------------------
    # data["cameras"] = [{id, name, source, zones, calibration, ...camera-section overrides (fps, size, hfov_deg)}].
    # A config without it (v0.1: one `camera` section + top-level zones/calibration) is read as one camera.
    def cameras(self) -> list[dict]:
        with self._lock:
            cams = self.data.get("cameras")
            if not cams:
                c = self.data["camera"]
                cams = [{"id": slug(c.get("name") or "camera"), "name": c.get("name") or "Camera",
                         "source": c.get("source"), "zones": self.data.get("zones") or [],
                         "calibration": self.data.get("calibration")}]
                self.data["cameras"] = cams
            return cams

    def camera_entry(self, key: str) -> dict | None:
        return next((c for c in self.cameras() if c["id"] == key), None)

    def add_camera(self, entry: dict) -> dict:
        self.cameras()
        with self._lock:
            ids = {c["id"] for c in self.data["cameras"]}
            base = slug(entry.get("id") or entry.get("name") or "camera")
            key, n = base, 2
            while key in ids:
                key, n = f"{base}-{n}", n + 1
            e = {"id": key, "name": str(entry.get("name") or key)[:64], "source": entry["source"], "zones": [],
                 "calibration": None}
            for k in ("fps", "size", "hfov_deg", "detect_fps", "stream_width"):
                if k in entry:
                    e[k] = entry[k]
            self.data["cameras"].append(e)
            self.save()
            return e

    def remove_camera(self, key: str) -> bool:
        self.cameras()
        with self._lock:
            n = len(self.data["cameras"])
            self.data["cameras"] = [c for c in self.data["cameras"] if c["id"] != key]
            ok = len(self.data["cameras"]) != n
            if ok:
                self.save()
            return ok

    def update_camera(self, key: str, patch: dict) -> None:
        with self._lock:
            for c in self.data.get("cameras") or []:
                if c["id"] == key:
                    for k, v in patch.items():
                        c[k] = copy.deepcopy(v)
            self.save()


def slug(s: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-") or "camera"


class CameraView:
    """What one camera's pipeline sees: the global config, with `camera` = global camera section + this camera's
    overrides, and `zones` / `calibration` = this camera's own. Writes to zones / calibration go to the camera."""

    PER_CAMERA = ("zones", "calibration")

    def __init__(self, cfg: Config, key: str):
        self.cfg, self.key = cfg, key

    @property
    def entry(self) -> dict:
        return self.cfg.camera_entry(self.key) or {}

    def __getitem__(self, k):
        if k == "camera":
            e = self.entry
            return {**self.cfg["camera"], **{kk: v for kk, v in e.items() if kk not in self.PER_CAMERA + ("id",)}}
        if k in self.PER_CAMERA:
            return self.entry.get(k)
        return self.cfg[k]

    def get(self, k, default=None):
        try:
            v = self[k]
        except KeyError:
            return default
        return default if v is None else v

    def update(self, patch: dict, save: bool = True):
        mine = {k: v for k, v in patch.items() if k in self.PER_CAMERA}
        if mine:
            self.cfg.update_camera(self.key, mine)
        rest = {k: v for k, v in patch.items() if k not in self.PER_CAMERA}
        if rest:
            self.cfg.update(rest, save)
        return self.cfg.data
