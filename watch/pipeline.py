"""The camera loop: source -> motion gate -> detector on moving regions -> tracker -> events.

Runs in its own thread. Events are handed to `on_event(event_dict, snapshot)` (the server does the Claude check and
dispatch on its own loop, so a slow API call never stalls the camera).
"""
from __future__ import annotations

import logging
import math
import subprocess
import threading
import time

import cv2
import numpy as np

from .detector import Box, DFineDetector, MotionOnlyDetector
from .events import Event
from .geometry import Pose4, TagMount, TagSample, cal_from_dict, solve_from_tags
from .motion import MotionGate, crop_for_detector
from .tags import TagDetector
from .tracker import Tracker
from .travel import describe, motion_of
from .zones import point_watched, redact, watch_mask

log = logging.getLogger("watch.pipeline")


def _cpu_seconds(pid: int) -> float | None:
    try:
        out = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None
    if not out:
        return None
    parts = out.replace("-", ":").split(":")
    try:
        secs = 0.0
        for p in parts:
            secs = secs * 60 + float(p)
        return secs
    except ValueError:
        return None


def _edge_of(b: Box, size) -> str | None:
    """The frame edge the last box touched (it walked out there), else None (it vanished mid-frame: hidden)."""
    from .travel import _edge_near
    W, H = size
    if b.x0 <= 0.03 * W:
        return "left"
    if b.x1 >= 0.97 * W:
        return "right"
    if b.y1 >= 0.97 * H:
        return "bottom"
    return _edge_near((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, W, H, frac=0.08)


class TagCollector:
    """Collects (frame time, tag corners) while active; poses are looked up at solve time so the camera-to-hub
    latency can be fitted."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.det = TagDetector(cfg.get("id", 0))
        self.active = False
        self.raw: list[tuple[float, list]] = []  # (t_frame monotonic, corners 4x2)
        self.seen = 0
        self.last_t: float | None = None
        self.last_corners = None

    def start(self):
        self.active, self.raw, self.seen = True, [], 0

    def stop(self):
        self.active = False

    def on_frame(self, t, frame, regions):
        dets = self.det.detect(frame)
        if not dets:
            for r in regions:  # small far tags: 2x upscaled crop around each motion region
                x0, y0, x1, y1 = crop_for_detector(r, (frame.shape[1], frame.shape[0]), min_side=160, pad_frac=0.2)
                crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                d = self.det.detect(crop)
                if d:
                    dets = [(i, c / 2 + [x0, y0]) for i, c in d]
                    break
        if dets:
            self.seen += 1
            self.last_t, self.last_corners = t, dets[0][1]
            if self.active:
                self.raw.append((t, dets[0][1].tolist()))
        return dets

    def samples(self, poses, latency: float):
        out, rejected = [], {"no_pose": 0, "moving": 0, "frame_mix": 0}
        frames = set()
        for t, c in self.raw:
            p = poses.at(t - latency)
            if p is None:
                rejected["no_pose"] += 1
                continue
            if p.speed > self.cfg.get("max_speed", 0.6) or p.yaw_rate > self.cfg.get("max_yaw_rate", 0.6):
                rejected["moving"] += 1
                continue
            frames.add((p.frame, p.map_name))
            out.append(TagSample(c, (p.x, p.y, p.z, p.yaw), p.ground_z, t))
        return out, rejected, frames

    def solve(self, poses, image_size, f_known=None):
        mount = TagMount(size=self.cfg.get("size_m", 0.12), dx=self.cfg.get("dx", 0.0), dy=self.cfg.get("dy", 0.0),
                         dz=self.cfg.get("dz", 0.09))
        fixed = self.cfg.get("latency_fixed")
        lats = [float(fixed)] if fixed is not None else [round(0.05 * i, 2) for i in range(0, 11)]
        best, info = None, []
        for lat in lats:
            s, rej, frames = self.samples(poses, lat)
            if len(frames) > 1:
                raise ValueError(f"poses span several frames/maps {sorted(frames, key=str)}: restart the collection")
            if len(s) < 8:
                info.append({"latency_s": lat, "n": len(s), "rejected": rej})
                continue
            frame, map_name = next(iter(frames))
            cal = solve_from_tags(s, mount, image_size, f_known=f_known, frame=frame, map_name=map_name)
            info.append({"latency_s": lat, "n": cal.n, "residual_px": cal.residual_px, "residual_m": cal.residual_m})
            if best is None or cal.residual_px < best.residual_px:
                best = cal
                best.extra["latency_s"] = lat
                best.extra["rejected"] = rej
        if best is None:
            raise ValueError(f"not enough usable tag sightings: {info[-1] if info else 'none collected'}")
        best.extra["latency_scan"] = info
        return best


def make_detector(cfg):
    d = cfg["detector"]
    if d.get("kind") == "motion":
        return MotionOnlyDetector()
    # labels filtered per frame (config labels + the labels active rules need)
    return DFineDetector(min_confidence=d.get("min_confidence", 0.45), threads=d.get("threads", 2), labels=None)


class SharedDetector:
    """One model for every camera's pipeline: loaded on first use (by whichever camera moves first, in its own
    thread; startup never waits), then shared. DFineDetector serialises inference with its own lock."""

    def __init__(self):
        self._det = None
        self._lock = threading.Lock()

    def get(self, cfg):
        if self._det is None:
            with self._lock:
                if self._det is None:
                    self._det = make_detector(cfg)
        return self._det

    @property
    def loaded(self):
        return self._det


class Pipeline:
    def __init__(self, cfg, source_factory, robot=None, on_event=None, detector=None, on_track=None):
        self.cfg = cfg
        self.source_factory = source_factory
        self.robot = robot
        self.on_event = on_event
        # on_track(event_id, info): the evented track moved on / left the view (direction of travel, go2live 12-13)
        self.on_track = on_track
        self._detector = detector
        self.motion = MotionGate(**{k: v for k, v in cfg["motion"].items()
                                    if k in ("work_width", "min_area_frac", "var_threshold")})
        self.tracker = Tracker()
        self.tags = TagCollector(cfg["tag"])
        self.cal = cal_from_dict(cfg.get("calibration"))
        self.size = tuple(cfg["camera"]["size"])
        self.mask = None
        self.set_zones(cfg.get("zones") or [])
        self.running = False
        self.thread: threading.Thread | None = None
        self.preview_jpeg: bytes | None = None
        self.raw_jpeg: bytes | None = None
        self.preview_wanted = 0  # >0 while someone watches the live view (boxes)
        self.raw_wanted = 0  # >0 while someone pulls /video.mjpeg (no boxes)
        self._raw_t = 0.0
        self.raw_size = None
        self._preview_cond = threading.Condition()
        self.stats = {"fps": 0.0, "frames": 0, "loop_ms": 0.0, "detector_ms": None, "detector_runs": 0,
                      "motion_frac": 0.0, "cpu_pct_watch": None, "cpu_pct_ffmpeg": None, "events": 0,
                      "source": None, "error": None, "tags_seen": 0, "robot_suppressed": 0}
        self.last_boxes: list[dict] = []
        self._det_busy_until = 0.0
        self.extra_labels: set[str] = set()  # labels active rules need (server keeps it current)
        self._det_last = -1e9
        self._recent_events: list[tuple[float, str, float, float]] = []

    # config ----------------------------------------------------------------------------------------------
    @property
    def detector(self):
        if isinstance(self._detector, SharedDetector):
            return self._detector.get(self.cfg)
        if self._detector is None:
            self._detector = make_detector(self.cfg)
        return self._detector

    def set_zones(self, zones):
        self.zones = zones
        self.mask = watch_mask(zones, self.size)
        self.motion.set_mask(self.mask)

    def set_calibration(self, cal):
        self.cal = cal

    def ground_of(self, u, v) -> dict | None:
        if self.cal is None:
            return None
        g = self.cal.pixel_to_ground(u, v)
        if g is None:
            return None
        return {"x": round(g[0], 3), "y": round(g[1], 3), "frame": self.cal.frame, "map": self.cal.map_name}

    # loop ------------------------------------------------------------------------------------------------
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, name="watch-pipeline", daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)

    def _run(self):
        """Open the source and loop; a missing/busy/dropped camera is retried with backoff (2 -> 30 s) for as
        long as Watch runs. A finite source (file, folder, synthetic) ends the loop when it ends."""
        backoff = 2.0
        while self.running:
            try:
                src = self.source_factory()
            except Exception as e:
                self.stats["error"] = f"source: {e}"[:300]
                self.stats["source_up"] = False
                log.warning("source failed (retry in %.0f s): %s", backoff, e)
                self._sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                continue
            self.stats["source"], self.stats["error"], self.stats["source_up"] = src.name, None, True
            got = self._loop(src)
            self.stats["source_up"] = False
            finite = not hasattr(src, "proc")
            if finite or not self.running:
                break
            backoff = 2.0 if got else min(backoff * 2, 30.0)
            self.stats["error"] = self.stats.get("error") or "source ended"
            log.warning("source ended (retry in %.0f s)", backoff)
            self._sleep(backoff)
        self.running = False

    def _sleep(self, s):
        end = time.monotonic() + s
        while self.running and time.monotonic() < end:
            time.sleep(0.2)

    def _loop(self, src) -> int:
        """Frames from one opened source. Every frame feeds the live stream; the detection pipeline runs at most
        camera.detect_fps. Returns the number of frames read."""
        warm_until = time.monotonic() + float(self.cfg["camera"].get("warmup_s", 0) or 0)
        n0, t0, got = 0, time.monotonic(), 0
        cpu0, ffcpu0 = time.process_time(), None
        ffpid = getattr(getattr(src, "proc", None), "pid", None)
        last_proc = -1e9
        try:
            while self.running:
                r = src.read()
                if r is None:
                    break
                got += 1
                t, frame = r
                if (frame.shape[1], frame.shape[0]) != self.size:
                    frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
                if t < warm_until:
                    continue
                dfps = float(self.cfg["camera"].get("detect_fps") or self.cfg["camera"].get("fps", 4))
                if t - last_proc >= 1.0 / max(dfps, 0.1) - 0.01:
                    last_proc = t
                    tl = time.monotonic()
                    self.process(t, frame)
                    self.stats["loop_ms"] = round((time.monotonic() - tl) * 1e3, 1)
                    self.stats["frames"] += 1
                    n0 += 1
                else:
                    self._render_raw(frame)
                self.stats["stream_frames"] = self.stats.get("stream_frames", 0) + 1
                dt = time.monotonic() - t0
                if dt >= 5.0:
                    self.stats["fps"] = round(n0 / dt, 2)
                    cpu1 = time.process_time()
                    self.stats["cpu_pct_watch"] = round(100 * (cpu1 - cpu0) / dt, 1)
                    if ffpid:
                        c = _cpu_seconds(ffpid)
                        if c is not None and ffcpu0 is not None:
                            self.stats["cpu_pct_ffmpeg"] = round(100 * (c - ffcpu0) / dt, 1)
                        ffcpu0 = c
                    cpu0, n0, t0 = cpu1, 0, time.monotonic()
        except Exception as e:
            log.exception("pipeline crashed")
            self.stats["error"] = f"pipeline: {type(e).__name__}: {e}"
        finally:
            src.close()
        return got

    def process(self, t: float, frame: np.ndarray) -> list[dict]:
        """One frame. Returns the events raised (also handed to on_event)."""
        W, H = self.size
        regions = self.motion.regions(frame)
        self.stats["motion_frac"] = round(self.motion.last_changed_frac, 4)
        tags = self.tags.on_frame(t, frame, regions) if self.tags.active else []
        self.stats["tags_seen"] = self.tags.seen
        boxes: list[Box] = []
        dcfg = self.cfg["detector"]
        # CPU budget: at most `max_crops` detector runs per frame (largest regions first; the rest are merged into
        # one crop), and none while the previous detector frame overran the frame period (catch up first).
        max_crops = int(dcfg.get("max_crops", 2))
        if len(regions) > max_crops:
            regions = sorted(regions, key=lambda r: -(r[2] - r[0]) * (r[3] - r[1]))
            rest = regions[max_crops - 1:]
            regions = regions[:max_crops - 1] + [(min(r[0] for r in rest), min(r[1] for r in rest),
                                                  max(r[2] for r in rest), max(r[3] for r in rest))]
        c = self.cfg["camera"]
        period = 1.0 / max(float(c.get("detect_fps") or c.get("fps", 4)), 0.1)  # the detection frame period
        min_gap = 1.0 / max(float(dcfg.get("max_hz", 2.0)), 0.05)
        if regions and t - self._det_last < min_gap:  # frame time: deterministic for files/tests
            regions = []  # motion still tracked; the detector rests until its next slot
        if self._det_busy_until > time.monotonic():
            self.stats["detector_skipped"] = self.stats.get("detector_skipped", 0) + 1
            regions_det = []
        else:
            regions_det = regions
        t_det = time.monotonic()
        if regions_det:
            self._det_last = t
        for r in regions_det:
            if isinstance(self.detector, MotionOnlyDetector):
                boxes.append(Box("motion", 0.5, *r))
                continue
            x0, y0, x1, y1 = crop_for_detector(r, (W, H))
            for b in self.detector.detect(frame[y0:y1, x0:x1]):
                boxes.append(b.shifted(x0, y0))
            self.stats["detector_ms"] = round(self.detector.last_ms or 0, 1)
            self.stats["detector_runs"] += 1
        spent = time.monotonic() - t_det
        if spent > 0.8 * period:  # the detector ate most of a frame period: give the CPU the next one
            self._det_busy_until = time.monotonic() + spent
        # one object seen from two overlapping crops: keep the stronger box
        boxes.sort(key=lambda b: -b.confidence)
        uniq: list[Box] = []
        from .detector import iou
        allowed = set(dcfg.get("labels") or []) | self.extra_labels
        for b in boxes:
            if allowed and b.label not in allowed and b.label != "motion":
                continue
            if (b.x1 - b.x0) < dcfg.get("min_box_px", 12) or (b.y1 - b.y0) < dcfg.get("min_box_px", 12):
                continue
            if not point_watched(self.mask, *b.foot):
                continue
            if any(o.label == b.label and iou(o, b) > 0.5 for o in uniq):
                continue
            uniq.append(b)
        tracks = self.tracker.update(uniq, t)
        for tr in self.tracker.ended:
            if tr.event_id and not getattr(tr, "is_robot", False):
                self._track_update(tr, "left", t)
        robot_xy = self._robot_xy()
        events, shown = [], []
        for tr in tracks:
            b = tr.box
            g = self.ground_of(*b.foot)
            is_robot = False
            if g and robot_xy and g["frame"] == robot_xy[2]:
                is_robot = math.hypot(g["x"] - robot_xy[0], g["y"] - robot_xy[1]) <= \
                    (self.robot and self.cfg["robot"].get("ignore_radius_m", 1.0))
            if not is_robot and not tr.evented and not getattr(tr, "tag_checked", False):
                # no calibration needed: the robot wears its tag. Checked once per track, on its box only.
                tr.tag_checked = True
                is_robot = tr.is_robot = self._box_has_tag(frame, b)
            is_robot = is_robot or getattr(tr, "is_robot", False)
            shown.append({"label": tr.label, "conf": round(b.confidence, 2), "box": b.as_list(), "track": tr.id,
                          "ground": g, "robot": is_robot})
            if is_robot:
                if not tr.evented:
                    self.stats["robot_suppressed"] += 1
                tr.evented = True  # the robot itself: never an event
                continue
            if tr.evented and tr.event_id and tr.last_t == t and \
                    t - tr.last_update >= float(self.cfg["events"].get("track_update_s", 3.0)):
                tr.last_update = t
                self._track_update(tr, "moving", t)
            if tr.evented or tr.hits < dcfg.get("min_hits", 2):
                continue
            tr.evented = True
            if self._cooldown(tr.label, g, t):
                continue
            mo = motion_of(tr.path, self.size, self.ground_of)
            ev = Event(camera=getattr(self, "camera_id", None) or self.cfg["camera"]["name"], label=tr.label, confidence=round(tr.best_conf, 3),
                       box=b.as_list(), foot=[round(b.foot[0], 1), round(b.foot[1], 1)], ground=g, track=tr.id,
                       description=f"{tr.label} (detector)" + (f", {describe(mo)}" if mo else ""), motion=mo)
            tr.event_id, tr.last_update = ev.id, t
            snap = redact(frame, self.zones)
            self.stats["events"] += 1
            d = ev.to_dict()
            events.append(d)
            if self.on_event:
                self.on_event(ev, snap)
        self.last_boxes = shown
        self._render(frame, regions, shown, tags)
        return events

    def _track_update(self, tr, state: str, t: float) -> None:
        """The evented track's newest box + direction of travel -> on_track (state "moving" or "left": unseen for
        the tracker's max age, so it walked out of view or hid)."""
        if not self.on_track:
            return
        b = tr.box
        info = {"state": state, "label": tr.label, "box": b.as_list(), "foot": [round(b.foot[0], 1), round(b.foot[1], 1)],
                "ground": self.ground_of(*b.foot), "motion": motion_of(tr.path, self.size, self.ground_of),
                "seen_ago_s": round(max(0.0, t - tr.last_t), 1), "ts": time.time()}
        if state == "left":
            info["exit_edge"] = _edge_of(b, self.size)
        try:
            self.on_track(tr.event_id, info)
        except Exception:
            log.warning("on_track failed", exc_info=True)

    def _box_has_tag(self, frame, b) -> bool:
        H, W = frame.shape[:2]
        pw, ph = 0.15 * (b.x1 - b.x0), 0.15 * (b.y1 - b.y0)
        x0, y0 = int(max(0, b.x0 - pw)), int(max(0, b.y0 - ph))
        x1, y1 = int(min(W, b.x1 + pw)), int(min(H, b.y1 + ph))
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return False
        if max(crop.shape[:2]) < 400:
            crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        return bool(self.tags.det.detect(crop))

    def _cooldown(self, label, g, t) -> bool:
        cd = float(self.cfg["events"].get("cooldown_s", 30))
        self._recent_events = [e for e in self._recent_events if t - e[0] <= cd]
        for et, el, ex, ey in self._recent_events:
            if el == label and (g is None or ex is None or math.hypot(g["x"] - ex, g["y"] - ey) < 1.5):
                return True
        self._recent_events.append((t, label, g["x"] if g else None, g["y"] if g else None))
        return False

    def _robot_xy(self):
        if not self.robot:
            return None
        p = self.robot.poses.latest()
        if p is None or time.monotonic() - p.t > 1.0:
            return None
        return p.x, p.y, p.frame

    # preview ---------------------------------------------------------------------------------------------
    def _render(self, frame, regions, shown, tags):
        self._render_raw(frame)
        if self.preview_wanted <= 0:
            return
        W, H = self.size
        s = 960 / W
        img = cv2.resize(redact(frame, self.zones), (960, int(H * s)), interpolation=cv2.INTER_AREA)
        for z in self.zones:
            pts = np.array([[p[0] * 960, p[1] * H * s] for p in z.get("points", [])], np.int32)
            if len(pts) >= 3:
                cv2.polylines(img, [pts], True, (0, 0, 255) if z.get("kind") == "exclude" else (0, 200, 0), 1)
        for r in regions:
            cv2.rectangle(img, (int(r[0] * s), int(r[1] * s)), (int(r[2] * s), int(r[3] * s)), (120, 120, 120), 1)
        for d in shown:
            x0, y0, x1, y1 = [int(v * s) for v in d["box"]]
            col = (255, 160, 0) if d["robot"] else (0, 220, 255)
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
            txt = f"{'robot' if d['robot'] else d['label']} {d['conf']:.2f}"
            if d["ground"]:
                txt += f" ({d['ground']['x']:.1f},{d['ground']['y']:.1f})"
            cv2.putText(img, txt, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            cv2.circle(img, (int((x0 + x1) / 2), y1), 3, col, -1)
        for _, c in tags:
            cv2.polylines(img, [np.round(np.asarray(c) * s).astype(np.int32)], True, (255, 0, 255), 2)
        if self.robot and self.cal is not None:
            p = self._robot_xy()
            if p and p[2] == self.cal.frame:
                px = self.cal.ground_to_pixel(p[0], p[1])
                if px and 0 <= px[0] < W and 0 <= px[1] < H:
                    cv2.drawMarker(img, (int(px[0] * s), int(px[1] * s)), (255, 160, 0), cv2.MARKER_CROSS, 16, 2)
        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
        with self._preview_cond:
            self.preview_jpeg = jpg
            self._preview_cond.notify_all()

    def _render_raw(self, frame):
        """Redacted frame, no boxes, camera.stream_width wide (the hub feed, calibration clicks). Encoded on
        every frame while someone pulls /video.mjpeg, else at most once a second."""
        now = time.monotonic()
        if not (self.raw_wanted > 0 or self.raw_jpeg is None or now - self._raw_t >= 1.0):
            return
        self._raw_t = now
        W, H = self.size
        sw = int(self.cfg["camera"].get("stream_width") or W)
        img = redact(frame, self.zones)
        if sw < W:
            img = cv2.resize(img, (sw, int(round(H * sw / W))), interpolation=cv2.INTER_AREA)
        raw = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with self._preview_cond:
            self.raw_jpeg, self.raw_size = raw, (img.shape[1], img.shape[0])
            self._preview_cond.notify_all()

    def wait_preview(self, timeout=2.0, raw=False) -> bytes | None:
        with self._preview_cond:
            self._preview_cond.wait(timeout)
            return self.raw_jpeg if raw else self.preview_jpeg
