"""Local web UI + JSON/WebSocket API (aiohttp). Binds 127.0.0.1 by default: the UI shows the camera.

    GET  /                         UI (live view, events, calibration, zones, settings)
    GET  /stream.mjpg              live view with boxes (only rendered while someone watches)
    GET  /frame.jpg                latest frame, 960 px wide, exclude zones blacked out (for calibration clicks)
    GET  /video.mjpeg              the same frames as a stream, no boxes (what a robot hub shows its users)
    WS   /hub/events               events in the hub's camera_event shape (brief "External cameras" v1)
    GET  /rules  POST /rules {text, action?, active_until?, cameras?, labels?, zones?, cooldown_s?, created_by?}
    DELETE /rules/{id}             standing orders (watch/rules.py, contract v1.1)
    GET  /events?since=&camera=&limit=   recent events, camera_event shape, newest first
    GET  /api/status               pipeline, robot, vision, calibration summary
    GET  /api/events?limit=        newest first
    GET  /api/events/{id}
    POST /api/events/{id}/dispatch send the robot to look (manual)
    POST /api/events/{id}/cancel
    GET  /snapshots/{id}.jpg
    GET  /api/config               POST /api/config {partial}: zones, dispatch, vision, detector, tag, events
    GET  /api/calibration          DELETE /api/calibration
    POST /api/calibration/manual   {points: [[u, v, x, y], ...] full-res px + metres, frame?: "M"|"odom", map?}
    POST /api/calibration/tag      {action: "start"|"stop"|"solve"|"apply"}
    POST /api/ground               {u, v} -> ground point (full-res px)
    GET  /api/robot/map            the hub's map cloud thinned for a top-down click map (read-only proxy)
    WS   /ws                       {"t":"event"|"event_update"|"status", ...}
    POST /api/detect?labels=person&min_conf=0.4   body = one JPEG -> {w, h, ms, boxes:[{label, conf, box}]}: the
                                   D-FINE detector on someone else's frame (the hub's dog / rider cameras, go2live
                                   12-13); its own model instance, so the camera pipelines never wait on it

Live updates (go2live 12-13): while a dispatch job runs (robot.live_job()), every newer event with the job's label
from ANY camera (the same camera too, no rule cooldown, no rule judging) and the evented tracks' "still in view" /
"left the view" updates with their direction of travel go to that job (robot.update), at most one per camera per
LIVE_FWD_S ("left the view" always).

Many cameras, one process: camera-specific routes take ?camera=<id> (hub id "watch-<key>" or the key), default the
first camera. GET /cameras (list), POST /cameras/add {name, source} (runtime, persisted), DELETE /cameras/{id},
GET /cameras/discover (AVFoundation devices, ONVIF WS-Discovery, mDNS RTSP services on the LAN).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path

from aiohttp import WSMsgType, web

from .geometry import cal_from_dict, solve_homography
from .vision import ClaudeJudge

log = logging.getLogger("watch.server")
LIVE_FWD_S = 10.0  # live updates to a running dispatch job: at most one per camera this often ("left" always goes)
WEB = Path(__file__).with_name("web")


class Cam:
    """One camera: its config view, its pipeline, and per-camera UI state."""

    def __init__(self, key: str, view, pipe):
        self.key, self.view, self.pipe = key, view, pipe
        self.id = "watch-" + key  # the hub's camera id
        pipe.camera_id = self.id
        self.pending_cal = None
        self._meta_key = None
        self._meta = None

    @property
    def name(self) -> str:
        return self.view["camera"].get("name") or self.key


def _mask_source(src: str) -> str:
    """rtsp://user:pass@host/... -> rtsp://user:***@host/... (never show credentials)."""
    import re
    return re.sub(r"(//[^:/@]+):[^@/]+@", r"\1:***@", str(src))


class App:
    def __init__(self, cfg, pipeline=None, store=None, robot=None, judge: ClaudeJudge | None = None, rules=None,
                 pipe_factory=None):
        """pipeline: one ready Pipeline (single camera, tests). pipe_factory(view) -> Pipeline: one per camera in
        cfg.cameras() and per camera added at runtime (the shared detector lives in the factory)."""
        self.cfg, self.store, self.robot = cfg, store, robot
        self.judge = judge or ClaudeJudge(**cfg["vision"])
        self.pipe_factory = pipe_factory
        self.cams: dict[str, Cam] = {}
        if pipeline is not None:
            from .config import slug
            key = slug(cfg["camera"].get("name") or "camera")
            self.cams["watch-" + key] = Cam(key, cfg, pipeline)
        else:
            from .config import CameraView
            for e in cfg.cameras():
                self._add_cam(e["id"], CameraView(cfg, e["id"]))
        if rules is None:
            from .rules import Rules
            rules = Rules(Path(store.root).parent / "rules.json")
        self.rules = rules
        self.rules.on_change = self._rules_changed
        self.ws: set[web.WebSocketResponse] = set()
        self.hub_ws: set[web.WebSocketResponse] = set()
        self._hub_ws_cam: dict = {}  # hub events socket -> camera id it asked for (None = all)
        self.loop: asyncio.AbstractEventLoop | None = None
        self._last_auto: dict[str, float] = {}
        self._rule_try: dict[str, float] = {}
        self._live_fwd: dict[str, float] = {}  # camera id -> last live update sent to a running job
        self._det = None  # /api/detect's own detector (loaded on first use)
        self._det_lock = asyncio.Lock()
        for cam in self.cams.values():
            cam.pipe.on_track = self._track_cb(cam)
        self._rules_changed()

    def _add_cam(self, key, view) -> Cam:
        cam = Cam(key, view, self.pipe_factory(view))
        cam.pipe.on_event = self._on_event_thread
        cam.pipe.on_track = self._track_cb(cam)
        self.cams[cam.id] = cam
        return cam

    @property
    def pipe(self):  # the first camera's pipeline (single-camera callers, tests)
        return next(iter(self.cams.values())).pipe

    def cam(self, req=None, cid: str | None = None) -> Cam:
        cid = cid or (req.query.get("camera") if req is not None else None)
        if not cid:
            return next(iter(self.cams.values()))
        c = self.cams.get(cid) or self.cams.get("watch-" + cid)
        if c is None:
            raise web.HTTPNotFound(text=f"no camera {cid}")
        return c

    def cam_of_event(self, d) -> Cam:
        c = d.get("camera")
        for cam in self.cams.values():
            if c in (cam.id, cam.key, cam.name):
                return cam
        return next(iter(self.cams.values()))

    # events ----------------------------------------------------------------------------------------------
    def _on_event_thread(self, ev, snapshot):
        """Called on a pipeline thread."""
        d = self.store.add(ev, snapshot)
        if self.loop:
            asyncio.run_coroutine_threadsafe(self._after_event(d, snapshot), self.loop)

    async def _after_event(self, d, snapshot):
        await self._broadcast({"t": "event", "event": d})
        if await self._forward_live(d):
            return  # a job for this label is running: live news for it, no rule / Claude check / second dispatch
        if self.judge.enabled:
            v = await asyncio.get_running_loop().run_in_executor(
                None, self.judge.judge, snapshot, d["box"], d["label"],
                (d["ground"]["x"], d["ground"]["y"]) if d.get("ground") else None)
            if v is not None:
                d = self.store.update(d["id"], vision=v, description=v["description"] or d["description"]) or d
                await self._broadcast({"t": "event_update", "event": d})
        await self._run_rules(d, snapshot)
        await self._maybe_auto_dispatch(d)

    def _track_cb(self, cam: Cam):
        def on_track(ev_id, info):  # pipeline thread
            if self.loop:
                asyncio.run_coroutine_threadsafe(self._after_track(ev_id, info), self.loop)
        return on_track

    async def _after_track(self, ev_id, info):
        old = self.store.get(ev_id)
        if old is None:
            return
        d = self.store.update(ev_id, last_seen=info, motion=info.get("motion") or old.get("motion")) or old
        await self._broadcast({"t": "event_update", "event": d})
        await self._forward_live(d, info)

    async def _forward_live(self, d, info=None) -> bool:
        """A running dispatch job + an event (info None) or a track update (info) with the job's label -> live
        update to the job. True = handled (also when rate-limited). The job's own event is the task: not resent."""
        r = self.robot
        job = r.live_job() if r is not None and hasattr(r, "live_job") else None
        if not job or d.get("label") != job.get("label"):
            return False
        if info is None and d.get("id") == job.get("event"):
            return False
        cam = self.cam_of_event(d)
        now = time.time()
        left = info is not None and info.get("state") == "left"
        if not left and now - self._live_fwd.get(cam.id, 0.0) < LIVE_FWD_S:
            return True
        self._live_fwd[cam.id] = now
        acc = None
        cal = cam.pipe.cal
        if cal is not None and cal.residual_m is not None:
            acc = max(0.3, 3 * cal.residual_m)
        try:
            res = await r.update(job, {**d, "camera": cam.name}, info, accuracy_m=acc,
                                 snapshot_url=f"/cameras/{cam.id}/events/{d['id']}.jpg")
            log.info("live update to %s from %s (%s): %s", job.get("task_id"), cam.id,
                     (info or {}).get("state") or "event", res.get("status"))
        except Exception:
            log.warning("live update failed", exc_info=True)
        return True

    async def api_detect(self, req):
        """One JPEG -> boxes (a second D-FINE instance, 2 threads: the camera pipelines never queue behind it)."""
        import cv2
        import numpy as np
        if self.cfg["detector"].get("kind") == "motion":
            return web.json_response({"error": "detector is motion-only"}, status=503)
        body = await req.read()
        try:
            min_conf = float(req.query.get("min_conf", 0.4))
        except ValueError:
            min_conf = 0.4
        labels = {x for x in (req.query.get("labels") or "").split(",") if x}
        loop = asyncio.get_running_loop()

        def run():
            img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return None
            if self._det is None:
                from .detector import DFineDetector
                self._det = DFineDetector(min_confidence=0.3, threads=2, labels=None)
            boxes = self._det.detect(img)
            return img.shape[1], img.shape[0], boxes
        async with self._det_lock:
            t0 = time.monotonic()
            out = await loop.run_in_executor(None, run)
        if out is None:
            return web.json_response({"error": "body is not an image"}, status=400)
        w, h, boxes = out
        return web.json_response({"w": w, "h": h, "ms": round((time.monotonic() - t0) * 1e3, 1), "boxes": [
            {"label": b.label, "conf": round(b.confidence, 3), "box": b.as_list()} for b in boxes
            if b.confidence >= min_conf and (not labels or b.label in labels)]})

    # rules (contract v1.1) ---------------------------------------------------------------------------------
    def _rules_changed(self):
        """Every detector also looks for the labels an active rule needs."""
        labels = self.rules.labels()
        for cam in self.cams.values():
            cam.pipe.extra_labels = labels
        if getattr(self, "loop", None):
            self.loop.call_soon_threadsafe(self.placement_changed)

    def _zone_checker(self, cam: Cam):
        def check(zones, event) -> bool:
            import cv2
            import numpy as np
            W, H = cam.pipe.size
            u, v = event["foot"][0] / W, event["foot"][1] / H
            return any(cv2.pointPolygonTest(np.array(z.get("points", z) if isinstance(z, dict) else z, np.float32),
                                            (float(u), float(v)), False) >= 0 for z in zones)
        return check

    async def _run_rules(self, d, snapshot):
        cam = self.cam_of_event(d)
        cands = self.rules.candidates(d, cam.id, self._zone_checker(cam))
        if not cands:
            return
        loop = asyncio.get_running_loop()
        for r in cands:
            key = (r["id"], cam.id)  # a burst of events: one Claude look per rule per camera
            if time.time() - self._rule_try.get(key, 0) < 20:
                continue
            self._rule_try[key] = time.time()
            v = await loop.run_in_executor(None, self.rules.judge, r, d, snapshot)
            if v is None or not v["match"]:
                if v is not None:
                    log.info("rule %s: no (%s)", r["id"], v["line"])
                continue
            self.rules.fired(r["id"], cam.id)
            rule = {"id": r["id"], "text": r["text"], "verdict": v["line"], "action": r["action"]}
            d = self.store.update(d["id"], rule=rule, description=v["line"] or d["description"]) or d
            log.info("rule %s fired on %s: %s", r["id"], d["id"], v["line"])
            await self._broadcast({"t": "event_update", "event": d})
            if r["action"] == "dispatch":
                await self.dispatch(d["id"], rule=r)
            break  # one rule per event

    def armed(self, d) -> tuple[bool, str]:
        dc = self.cfg["dispatch"]
        if dc.get("mode") != "auto":
            return False, "dispatch mode is not auto"
        if d["label"] not in (dc.get("armed_labels") or []):
            return False, f"label {d['label']} not armed"
        if not d.get("ground"):
            return False, "no ground point"
        if dc.get("require_claude", True) and self.judge.enabled:
            v = d.get("vision")
            if not v:
                return False, "no Claude verdict"
            if not v.get("worth_sending"):
                return False, "Claude: not worth sending"
        last = self._last_auto.get("any", 0)
        if time.time() - last < float(dc.get("cooldown_s", 120)):
            return False, "dispatch cooldown"
        return True, ""

    async def _maybe_auto_dispatch(self, d):
        ok, why = self.armed(d)
        if not ok:
            return
        self._last_auto["any"] = time.time()
        await self.dispatch(d["id"], auto=True)

    async def dispatch(self, ev_id: str, auto=False, rule: dict | None = None) -> dict:
        d = self.store.get(ev_id)
        if d is None:
            return {"status": "failed", "reason": "no such event"}
        if self.robot is None or self.cfg["dispatch"].get("mode") == "off":
            return {"status": "failed", "reason": "dispatch is off"}

        def on_update(disp):
            nd = self.store.update(ev_id, dispatch={**disp, "auto": auto})
            if nd and self.loop:
                asyncio.run_coroutine_threadsafe(self._broadcast({"t": "event_update", "event": nd}), self.loop)

        cam = self.cam_of_event(d)
        acc = None
        cal = cam.pipe.cal
        if cal is not None and cal.residual_m is not None:
            acc = max(0.3, 3 * cal.residual_m)
        if rule:
            res = await self.robot.dispatch({**d, "camera": cam.name}, on_update, accuracy_m=acc, rule=rule,
                                            snapshot_url=f"/cameras/{cam.id}/events/{d['id']}.jpg")
        else:
            res = await self.robot.dispatch({**d, "camera": cam.name}, on_update, accuracy_m=acc)
        res["auto"] = auto
        nd = self.store.update(ev_id, dispatch=res)
        await self._broadcast({"t": "event_update", "event": nd})
        return res

    async def _broadcast(self, m):
        if m.get("t") in ("event", "event_update") and self.hub_ws:
            he = self.hub_event(m["event"])
            hs = json.dumps(he)
            for ws in list(self.hub_ws):
                if self._hub_ws_cam.get(ws) and self._hub_ws_cam[ws] != he["camera"]:
                    continue  # the hub reads one events socket per camera
                try:
                    await ws.send_str(hs)
                except Exception:
                    self.hub_ws.discard(ws)
        s = json.dumps(m)
        for ws in list(self.ws):
            try:
                await ws.send_str(s)
            except Exception:
                self.ws.discard(ws)

    # status ----------------------------------------------------------------------------------------------
    def cam_status(self, cam: Cam) -> dict:
        cal, tc = cam.pipe.cal, cam.pipe.tags
        det = cam.pipe._detector
        det = det.loaded if hasattr(det, "loaded") else det
        return {
            "camera": {"id": cam.id, "key": cam.key, "name": cam.name, "source": cam.pipe.stats.get("source"),
                       "size": list(cam.pipe.size), "running": cam.pipe.running},
            "pipeline": cam.pipe.stats,
            "detector": getattr(det, "name", None),
            "calibration": None if cal is None else {
                "kind": cal.kind, "method": cal.method, "frame": cal.frame, "map": cal.map_name, "n": cal.n,
                "residual_m": cal.residual_m, "residual_px": getattr(cal, "residual_px", None)},
            "tag_collect": {"active": tc.active, "sightings": len(tc.raw), "seen_total": tc.seen,
                            "pending": None if cam.pending_cal is None else cam.pending_cal.to_dict()},
            "zones": len(cam.view.get("zones") or []),
        }

    def status(self, cam: Cam | None = None) -> dict:
        cam = cam or self.cam()
        return {
            **self.cam_status(cam),
            "cameras": [{"id": c.id, "key": c.key, "name": c.name, "running": c.pipe.running,
                         "calibrated": c.pipe.cal is not None, "fps": c.pipe.stats.get("fps")}
                        for c in self.cams.values()],
            "robot": None if self.robot is None else self.robot.status(),
            "vision": self.judge.status(),
            "rules": self.rules.status(),
            "dispatch": self.cfg["dispatch"],
            "privacy": {"recording": False, "retention_days": self.cfg["events"]["retention_days"]},
        }

    async def _status_loop(self):
        while True:
            await asyncio.sleep(1.0)
            if self.ws:
                await self._broadcast({"t": "status", "status": self.status()})

    async def _prune_loop(self):
        while True:
            await asyncio.sleep(3600)
            await asyncio.get_running_loop().run_in_executor(None, self.store.prune)

    # handlers --------------------------------------------------------------------------------------------
    async def index(self, req):
        return web.FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    async def _mjpeg(self, req, raw: bool):
        cam = self.cam(req)
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame",
                                           "Cache-Control": "no-cache"})
        await resp.prepare(req)
        attr = "raw_wanted" if raw else "preview_wanted"
        setattr(cam.pipe, attr, getattr(cam.pipe, attr) + 1)
        loop = asyncio.get_running_loop()
        try:
            while True:
                jpg = await loop.run_in_executor(None, cam.pipe.wait_preview, 2.0, raw)
                if jpg is None:
                    await asyncio.sleep(0.2)
                    continue
                await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                 str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            setattr(cam.pipe, attr, getattr(cam.pipe, attr) - 1)
        return resp

    async def stream(self, req):
        return await self._mjpeg(req, False)

    async def video(self, req):
        """Redacted frames without boxes, multipart JPEG (the hub's /cameras/{id}/video.mjpeg pulls this)."""
        return await self._mjpeg(req, True)

    # hub camera contract (brief "External cameras" v1, v1.1, v1.2) ----------------------------------------
    def camera_id(self, cam: Cam | None = None) -> str:
        return (cam or self.cam()).id

    def camera_info(self, cam: Cam | None = None) -> dict:
        cam = cam or self.cam()
        c = cam.view["camera"]
        src = str(c.get("source"))
        srv = self.cfg["server"]
        base = f"http://127.0.0.1:{srv['port']}"
        size = cam.pipe.size
        sw = min(int(c.get("stream_width") or size[0]), size[0])
        return {"id": cam.id, "name": cam.name,
                "kind": "usb" if src.startswith("avf:") else "rtsp" if src.startswith("rtsp") else "http"
                if src.startswith("http") else "file",
                "source_url": f"{base}/video.mjpeg?camera={cam.id}", "w": sw, "h": int(round(sw * size[1] / size[0])),
                "fps": c.get("fps"), "calibrated": cam.pipe.cal is not None,
                "events_url": f"ws://127.0.0.1:{srv['port']}/hub/events?camera={cam.id}", "watch_url": base,
                "rules_active": self.rules_active(cam), "meta": self.camera_meta(cam)}

    def camera_infos(self) -> list[dict]:
        return [self.camera_info(c) for c in self.cams.values()]

    def rules_active(self, cam: Cam | None = None) -> int:
        cid = self.camera_id(cam)
        return len([r for r in self.rules.active() if r.get("cameras") == "all" or cid in (r.get("cameras") or [])])

    def camera_meta(self, cam: Cam | None = None) -> dict:
        """External cameras v1.2 meta (watch/meta.py); cached until calibration / zones / rules change."""
        cam = cam or self.cam()
        zones = cam.view.get("zones") or []
        hf = cam.view["camera"].get("hfov_deg")
        key = (id(cam.pipe.cal), json.dumps(zones), self.rules_active(cam), hf)
        if cam._meta_key != key:
            from .meta import camera_meta
            cam._meta = camera_meta(cam.pipe.cal, zones, cam.pipe.size, hf, key[2])
            cam._meta_key = key
        return cam._meta

    def placement_changed(self):
        """Calibration / zones / rules / cameras changed: re-register now (not in up to 10 s)."""
        if self.robot is not None and hasattr(self.robot, "register_now"):
            self.robot.register_now()

    def hub_event(self, d) -> dict:
        """An event in the hub's camera_event shape: box [x, y, w, h] as 0..1 of the frame."""
        cam = self.cam_of_event(d)
        W, H = cam.pipe.size
        x0, y0, x1, y1 = d["box"]
        g = d.get("ground")
        return {"t": "camera_event", "camera": cam.id, "id": d["id"], "ts": d["ts"], "label": d["label"],
                "description": d.get("description"),
                "box": [round(x0 / W, 4), round(y0 / H, 4), round((x1 - x0) / W, 4), round((y1 - y0) / H, 4)],
                "ground": None if not g else {"x": g["x"], "y": g["y"], "frame": g.get("frame", "M")},
                "snapshot": f"/cameras/{cam.id}/events/{d['id']}.jpg",
                "source_snapshot": d["snapshot"], "vision": d.get("vision"), "dispatch": d.get("dispatch"),
                **({"rule": d["rule"]} if d.get("rule") else {})}

    async def hub_events_ws(self, req):
        """Events for the hub (contract camera_event). ?camera=<id>: only that camera's events (the hub opens one
        socket per registered camera and files what arrives under that camera); without it, every camera's."""
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(req)
        want = req.query.get("camera")
        self._hub_ws_cam[ws] = self.cam(cid=want).id if want and (want in self.cams or "watch-" + want in self.cams) \
            else None
        self.hub_ws.add(ws)
        try:
            async for _ in ws:
                pass
        finally:
            self.hub_ws.discard(ws)
            self._hub_ws_cam.pop(ws, None)
        return ws

    async def frame(self, req):
        cam = self.cam(req)
        if cam.pipe.raw_jpeg is None:
            raise web.HTTPServiceUnavailable(text="no frame yet")
        return web.Response(body=cam.pipe.raw_jpeg, content_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    async def api_status(self, req):
        return web.json_response(self.status(self.cam(req)))

    async def api_events(self, req):
        return web.json_response(self.store.list(int(req.query.get("limit", 100))))

    async def api_event(self, req):
        d = self.store.get(req.match_info["id"])
        if d is None:
            raise web.HTTPNotFound()
        return web.json_response(d)

    async def api_dispatch(self, req):
        return web.json_response(await self.dispatch(req.match_info["id"]))

    async def api_cancel(self, req):
        d = self.store.get(req.match_info["id"])
        if d is None or self.robot is None:
            raise web.HTTPNotFound()
        return web.json_response(await self.robot.cancel(d))

    async def snapshot(self, req):
        name = req.match_info["id"]
        if "/" in name or ".." in name:
            raise web.HTTPBadRequest()
        p = self.store.snap / f"{name}.jpg"
        if not p.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(p)

    EDITABLE = ("zones", "dispatch", "vision", "detector", "tag", "events")  # never robot URLs or the camera source over HTTP

    async def api_config(self, req):
        cam = self.cam(req)
        if req.method == "POST":
            patch = await req.json()
            patch = {k: v for k, v in patch.items() if k in self.EDITABLE}
            cam.view.update(patch)  # zones go to this camera, the rest is global
            if "zones" in patch:
                cam.pipe.set_zones(cam.view.get("zones") or [])
                self.placement_changed()
            if "vision" in patch:
                v = self.cfg["vision"]
                self.judge.enabled = bool(v.get("enabled"))
                self.judge.min_interval_s, self.judge.max_per_hour = v["min_interval_s"], v["max_per_hour"]
            if "detector" in patch:
                for c in self.cams.values():
                    det = c.pipe._detector
                    det = det.loaded if hasattr(det, "loaded") else det
                    if det is not None and hasattr(det, "min_confidence"):
                        det.min_confidence = self.cfg["detector"]["min_confidence"]
            if "tag" in patch:
                for c in self.cams.values():
                    c.pipe.tags.cfg = self.cfg["tag"]
            if "events" in patch:
                self.store.retention_days = float(self.cfg["events"]["retention_days"])
        out = {k: self.cfg.get(k) for k in self.EDITABLE + ("robot",)}
        out["zones"], out["calibration"] = cam.view.get("zones") or [], cam.view.get("calibration")
        return web.json_response(out)

    def _set_cal(self, cam: Cam, cal):
        cam.view.update({"calibration": None if cal is None else cal.to_dict()})
        cam.pipe.set_calibration(cal)
        self.placement_changed()

    async def api_calibration(self, req):
        cam = self.cam(req)
        if req.method == "DELETE":
            self._set_cal(cam, None)
        cal = cam.pipe.cal
        return web.json_response(None if cal is None else cal.to_dict())

    async def api_cal_manual(self, req):
        cam = self.cam(req)
        body = await req.json()
        try:
            cal = solve_homography(body["points"], cam.pipe.size, frame=body.get("frame", "M"), map_name=body.get("map"))
        except (KeyError, ValueError) as e:
            return web.json_response({"ok": False, "reason": str(e)}, status=400)
        self._set_cal(cam, cal)
        return web.json_response({"ok": True, "calibration": cal.to_dict()})

    async def api_cal_tag(self, req):
        cam = self.cam(req)
        body = await req.json()
        a, tc = body.get("action"), cam.pipe.tags
        if a == "start":
            if self.robot is None:
                return web.json_response({"ok": False, "reason": "no robot pose feed (robot.state_url)"}, status=400)
            tc.start()
            cam.pending_cal = None
        elif a == "stop":
            tc.stop()
        elif a == "solve":
            hf = cam.view["camera"].get("hfov_deg")
            import math
            f_known = cam.pipe.size[0] / 2 / math.tan(math.radians(hf) / 2) if hf else None
            try:
                cam.pending_cal = await asyncio.get_running_loop().run_in_executor(
                    None, tc.solve, self.robot.poses, cam.pipe.size, f_known)
            except ValueError as e:
                return web.json_response({"ok": False, "reason": str(e)}, status=400)
            return web.json_response({"ok": True, "calibration": cam.pending_cal.to_dict()})
        elif a == "apply":
            if cam.pending_cal is None:
                return web.json_response({"ok": False, "reason": "solve first"}, status=400)
            self._set_cal(cam, cam.pending_cal)
            cam.pending_cal = None
        else:
            return web.json_response({"ok": False, "reason": "action: start|stop|solve|apply"}, status=400)
        return web.json_response({"ok": True, "status": self.cam_status(cam)["tag_collect"]})

    async def api_ground(self, req):
        b = await req.json()
        return web.json_response(self.cam(req).pipe.ground_of(float(b["u"]), float(b["v"])))

    async def api_robot_map(self, req):
        """Read-only GET of the hub's /map/cloud (via the state URL's host), decoded and flattened to xy."""
        if self.robot is None or not getattr(self.robot, "state_url", ""):
            return web.json_response({"ok": False, "reason": "no hub"}, status=400)
        import base64

        import aiohttp
        import numpy as np
        base = self.robot.state_url.replace("ws://", "http://").replace("wss://", "https://").rsplit("/ws", 1)[0]
        try:
            async with aiohttp.ClientSession() as s:
                async with s.get(base + "/map/cloud?max=20000", timeout=aiohttp.ClientTimeout(total=10)) as r:
                    m = await r.json()
        except Exception as e:
            return web.json_response({"ok": False, "reason": type(e).__name__}, status=502)
        pts = np.frombuffer(base64.b64decode(m.get("data") or ""), np.float16).astype(np.float32).reshape(-1, 3)
        gz = m.get("ground_z")
        if len(pts) and gz is not None:
            pts = pts[(pts[:, 2] > gz + 0.1) & (pts[:, 2] < gz + 1.6)]
        xy = np.round(pts[:, :2], 2)
        p = self.robot.poses.latest()
        return web.json_response({"ok": True, "name": m.get("name"), "frame": "M", "xy": xy.tolist()[:20000],
                                  "robot": None if p is None else [p.x, p.y, p.yaw]})

    # cameras ----------------------------------------------------------------------------------------------
    def camera_listing(self) -> list[dict]:
        return [{"id": c.id, "key": c.key, "name": c.name, "source": _mask_source(c.view["camera"].get("source")),
                 "running": c.pipe.running, "live": bool(c.pipe.stats.get("source_up")),
                 "calibrated": c.pipe.cal is not None, "fps": c.pipe.stats.get("fps"),
                 "error": c.pipe.stats.get("error")} for c in self.cams.values()]

    async def api_cameras(self, req):
        return web.json_response({"cameras": self.camera_listing()})

    async def api_camera_add(self, req):
        if self.pipe_factory is None:
            return web.json_response({"error": "this Watch runs a fixed camera"}, status=400)
        try:
            body = await req.json()
        except ValueError:
            return web.json_response({"error": "json body"}, status=400)
        src = str((body or {}).get("source") or "").strip()
        import re
        if not (src.startswith(("avf:", "synth:")) or re.match(r"^(rtsps?|https?)://", src)):
            return web.json_response({"error": "source: avf:<device name>, rtsp://..., http(s)://... MJPEG"},
                                     status=400)
        if not src.startswith("synth:") and any(c.view["camera"].get("source") == src for c in self.cams.values()):
            return web.json_response({"error": "that source is already a camera"}, status=409)
        from .config import CameraView
        e = self.cfg.add_camera({"name": body.get("name") or src.split("/")[-1][:32], "source": src,
                                 **{k: body[k] for k in ("fps", "hfov_deg") if k in body}})
        cam = self._add_cam(e["id"], CameraView(self.cfg, e["id"]))
        cam.pipe.extra_labels = self.rules.labels()
        cam.pipe.start()
        self.placement_changed()
        log.info("camera %s added: %s", cam.id, _mask_source(src))
        return web.json_response({"camera": next(x for x in self.camera_listing() if x["id"] == cam.id)})

    async def api_camera_delete(self, req):
        cid = req.match_info["id"]
        cam = self.cams.get(cid) or self.cams.get("watch-" + cid)
        if cam is None:
            return web.json_response({"ok": False}, status=404)
        if len(self.cams) == 1:
            return web.json_response({"error": "the last camera stays (Watch needs one)"}, status=400)
        cam.pipe.stop()
        del self.cams[cam.id]
        self.cfg.remove_camera(cam.key)
        if self.robot is not None and hasattr(self.robot, "unregister"):
            await self.robot.unregister(cam.id)
        return web.json_response({"ok": True})

    async def api_discover(self, req):
        from .discover import discover
        used = {str(c.view["camera"].get("source")) for c in self.cams.values()}
        return web.json_response(await discover(used, timeout=float(req.query.get("timeout", 2.5))))

    # rules -------------------------------------------------------------------------------------------------
    async def api_rules(self, req):
        if req.method == "POST":
            try:
                body = await req.json()
            except ValueError:
                return web.json_response({"error": "json body"}, status=400)
            if isinstance(body, dict) and body.get("id") and "enabled" in body:  # on/off toggle: {id, enabled}
                r = self.rules.set_enabled(str(body["id"]), bool(body["enabled"]))
                return web.json_response({"rule": r} if r else {"error": "no rule"}, status=200 if r else 404)
            try:
                r = await asyncio.get_running_loop().run_in_executor(None, self.rules.add, body or {},
                                                                     [c.id for c in self.cams.values()])
            except ValueError as e:
                return web.json_response({"error": str(e)}, status=400)
            return web.json_response({"rule": r})
        return web.json_response({"rules": self.rules.listing()})

    async def api_rule_delete(self, req):
        ok = self.rules.delete(req.match_info["id"])
        return web.json_response({"ok": ok}, status=200 if ok else 404)

    async def api_hub_events(self, req):
        """Recent events in the hub's camera_event shape (snapshot = the hub path). since: unix ts or ISO."""
        q = req.query
        since = 0.0
        if q.get("since"):
            try:
                since = float(q["since"])
            except ValueError:
                from datetime import datetime
                try:
                    since = datetime.fromisoformat(q["since"]).timestamp()
                except ValueError:
                    return web.json_response({"error": "since: unix seconds or ISO"}, status=400)
        cam = q.get("camera")
        limit = max(1, min(int(q.get("limit", 50)), 500))
        out = [self.hub_event(d) for d in self.store.list(500) if d.get("ts", 0) > since]
        if cam:
            out = [e for e in out if e["camera"] in (cam, "watch-" + cam)]
        for e in out:
            e.pop("t", None)
        return web.json_response({"events": out[:limit]})

    async def ws_handler(self, req):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(req)
        self.ws.add(ws)
        await ws.send_str(json.dumps({"t": "status", "status": self.status()}))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT and msg.data == "ping":
                    await ws.send_str("pong")
        finally:
            self.ws.discard(ws)
        return ws

    # app -------------------------------------------------------------------------------------------------
    def make_app(self) -> web.Application:
        app = web.Application(client_max_size=4 * 1024 * 1024)
        r = app.router
        r.add_get("/", self.index)
        r.add_get("/stream.mjpg", self.stream)
        r.add_get("/frame.jpg", self.frame)
        r.add_get("/video.mjpeg", self.video)
        r.add_get("/hub/events", self.hub_events_ws)
        r.add_get("/api/status", self.api_status)
        r.add_post("/api/detect", self.api_detect)
        r.add_get("/api/events", self.api_events)
        r.add_get("/api/events/{id}", self.api_event)
        r.add_post("/api/events/{id}/dispatch", self.api_dispatch)
        r.add_post("/api/events/{id}/cancel", self.api_cancel)
        r.add_get("/snapshots/{id}.jpg", self.snapshot)
        r.add_route("*", "/api/config", self.api_config)
        r.add_route("*", "/api/calibration", self.api_calibration)
        r.add_post("/api/calibration/manual", self.api_cal_manual)
        r.add_post("/api/calibration/tag", self.api_cal_tag)
        r.add_post("/api/ground", self.api_ground)
        r.add_get("/api/robot/map", self.api_robot_map)
        r.add_get("/ws", self.ws_handler)
        r.add_route("GET", "/rules", self.api_rules)
        r.add_route("POST", "/rules", self.api_rules)
        r.add_delete("/rules/{id}", self.api_rule_delete)
        r.add_get("/events", self.api_hub_events)
        r.add_get("/cameras", self.api_cameras)
        r.add_post("/cameras/add", self.api_camera_add)
        r.add_get("/cameras/discover", self.api_discover)
        r.add_delete("/cameras/{id}", self.api_camera_delete)
        r.add_static("/static/", WEB)

        async def on_startup(app):
            self.loop = asyncio.get_running_loop()
            if self.robot:
                await self.robot.start()
            self._bg = [asyncio.create_task(self._status_loop()), asyncio.create_task(self._prune_loop())]
            if self.robot and hasattr(self.robot, "register_loop") and self.cfg["robot"].get("register_camera"):
                self._bg.append(asyncio.create_task(self.robot.register_loop(self.camera_infos)))
            for c in self.cams.values():
                c.pipe.start()

        async def on_cleanup(app):
            for c in self.cams.values():
                c.pipe.running = False
            for c in self.cams.values():
                c.pipe.stop()
            for t in getattr(self, "_bg", []):
                t.cancel()
            if self.robot and hasattr(self.robot, "unregister") and self.cfg["robot"].get("register_camera"):
                for c in self.cams.values():
                    await self.robot.unregister(c.id)
            if self.robot:
                await self.robot.stop()

        app.on_startup.append(on_startup)
        app.on_cleanup.append(on_cleanup)
        return app
