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
WEB = Path(__file__).with_name("web")


class App:
    def __init__(self, cfg, pipeline, store, robot=None, judge: ClaudeJudge | None = None, rules=None):
        self.cfg, self.pipe, self.store, self.robot = cfg, pipeline, store, robot
        self.judge = judge or ClaudeJudge(**cfg["vision"])
        if rules is None:
            from .rules import Rules
            rules = Rules(Path(store.root).parent / "rules.json")
        self.rules = rules
        self.rules.on_change = self._rules_changed
        self._rules_changed()
        self.ws: set[web.WebSocketResponse] = set()
        self.hub_ws: set[web.WebSocketResponse] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.pending_cal = None
        self._last_auto: dict[str, float] = {}
        self._rule_try: dict[str, float] = {}
        pipeline.on_event = self._on_event_thread

    # events ----------------------------------------------------------------------------------------------
    def _on_event_thread(self, ev, snapshot):
        """Called on the pipeline thread."""
        d = self.store.add(ev, snapshot)
        if self.loop:
            asyncio.run_coroutine_threadsafe(self._after_event(d, snapshot), self.loop)

    async def _after_event(self, d, snapshot):
        await self._broadcast({"t": "event", "event": d})
        if self.judge.enabled:
            v = await asyncio.get_running_loop().run_in_executor(
                None, self.judge.judge, snapshot, d["box"], d["label"],
                (d["ground"]["x"], d["ground"]["y"]) if d.get("ground") else None)
            if v is not None:
                d = self.store.update(d["id"], vision=v, description=v["description"] or d["description"]) or d
                await self._broadcast({"t": "event_update", "event": d})
        await self._run_rules(d, snapshot)
        await self._maybe_auto_dispatch(d)

    # rules (contract v1.1) ---------------------------------------------------------------------------------
    def _rules_changed(self):
        """The detector also looks for every label an active rule needs."""
        self.pipe.extra_labels = self.rules.labels()
        if getattr(self, "loop", None):
            self.loop.call_soon_threadsafe(self.placement_changed)

    def _rule_zone_check(self, zones, event) -> bool:
        import cv2
        import numpy as np
        W, H = self.pipe.size
        u, v = event["foot"][0] / W, event["foot"][1] / H
        return any(cv2.pointPolygonTest(np.array(z.get("points", z) if isinstance(z, dict) else z, np.float32),
                                        (float(u), float(v)), False) >= 0 for z in zones)

    async def _run_rules(self, d, snapshot):
        cands = self.rules.candidates(d, self.camera_id(), self._rule_zone_check)
        if not cands:
            return
        loop = asyncio.get_running_loop()
        for r in cands:
            if time.time() - self._rule_try.get(r["id"], 0) < 20:  # a burst of events: one Claude look per rule
                continue
            self._rule_try[r["id"]] = time.time()
            v = await loop.run_in_executor(None, self.rules.judge, r, d, snapshot)
            if v is None or not v["match"]:
                if v is not None:
                    log.info("rule %s: no (%s)", r["id"], v["line"])
                continue
            self.rules.fired(r["id"])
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

        acc = None
        cal = self.pipe.cal
        if cal is not None and cal.residual_m is not None:
            acc = max(0.3, 3 * cal.residual_m)
        if rule:
            res = await self.robot.dispatch(d, on_update, accuracy_m=acc, rule=rule,
                                            snapshot_url=f"/cameras/{self.camera_id()}/events/{d['id']}.jpg")
        else:
            res = await self.robot.dispatch(d, on_update, accuracy_m=acc)
        res["auto"] = auto
        nd = self.store.update(ev_id, dispatch=res)
        await self._broadcast({"t": "event_update", "event": nd})
        return res

    async def _broadcast(self, m):
        if m.get("t") in ("event", "event_update") and self.hub_ws:
            hs = json.dumps(self.hub_event(m["event"]))
            for ws in list(self.hub_ws):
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
    def status(self) -> dict:
        cal = self.pipe.cal
        tc = self.pipe.tags
        return {
            "camera": {"name": self.cfg["camera"]["name"], "source": self.pipe.stats.get("source"),
                       "size": list(self.pipe.size), "running": self.pipe.running},
            "pipeline": self.pipe.stats,
            "detector": getattr(self.pipe._detector, "name", None),
            "calibration": None if cal is None else {
                "kind": cal.kind, "method": cal.method, "frame": cal.frame, "map": cal.map_name, "n": cal.n,
                "residual_m": cal.residual_m, "residual_px": getattr(cal, "residual_px", None)},
            "tag_collect": {"active": tc.active, "sightings": len(tc.raw), "seen_total": tc.seen,
                            "pending": None if self.pending_cal is None else self.pending_cal.to_dict()},
            "robot": None if self.robot is None else self.robot.status(),
            "vision": self.judge.status(),
            "rules": self.rules.status(),
            "dispatch": self.cfg["dispatch"],
            "zones": len(self.cfg.get("zones") or []),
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

    async def stream(self, req):
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame",
                                           "Cache-Control": "no-cache"})
        await resp.prepare(req)
        self.pipe.preview_wanted += 1
        loop = asyncio.get_running_loop()
        try:
            while True:
                jpg = await loop.run_in_executor(None, self.pipe.wait_preview, 2.0)
                if jpg is None:
                    await asyncio.sleep(0.2)
                    continue
                await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                 str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            self.pipe.preview_wanted -= 1
        return resp

    async def video(self, req):
        """Redacted frames without boxes, multipart JPEG (the hub's /cameras/{id}/video.mjpeg pulls this)."""
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame",
                                           "Cache-Control": "no-cache"})
        await resp.prepare(req)
        self.pipe.raw_wanted += 1
        loop = asyncio.get_running_loop()
        try:
            while True:
                jpg = await loop.run_in_executor(None, self.pipe.wait_preview, 2.0, True)
                if jpg is None:
                    await asyncio.sleep(0.2)
                    continue
                await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                 str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            self.pipe.raw_wanted -= 1
        return resp

    # hub camera contract (brief "External cameras" v1) --------------------------------------------------
    def camera_id(self) -> str:
        return "watch-" + "".join(ch if ch.isalnum() else "-" for ch in self.cfg["camera"]["name"].lower())

    def camera_info(self) -> dict:
        src = str(self.cfg["camera"]["source"])
        srv = self.cfg["server"]
        base = f"http://127.0.0.1:{srv['port']}"
        sw = min(int(self.cfg["camera"].get("stream_width") or 1280), self.pipe.size[0])
        return {"id": self.camera_id(), "name": self.cfg["camera"]["name"],
                "kind": "usb" if src.startswith("avf:") else "rtsp" if src.startswith("rtsp") else "http"
                if src.startswith("http") else "file",
                "source_url": base + "/video.mjpeg", "w": sw, "h": int(round(sw * self.pipe.size[1] / self.pipe.size[0])),
                "fps": self.cfg["camera"]["fps"], "calibrated": self.pipe.cal is not None,
                "events_url": f"ws://127.0.0.1:{srv['port']}/hub/events", "watch_url": base,
                "rules_active": self.rules_active(), "meta": self.camera_meta()}

    def rules_active(self) -> int:
        return len([r for r in self.rules.active()
                    if r.get("cameras") == "all" or self.camera_id() in (r.get("cameras") or [])])

    def camera_meta(self) -> dict:
        """External cameras v1.2 meta (watch/meta.py); cached until calibration / zones / rules change."""
        key = (id(self.pipe.cal), json.dumps(self.cfg.get("zones") or []), self.rules_active(),
               self.cfg["camera"].get("hfov_deg"))
        if getattr(self, "_meta_key", None) != key:
            from .meta import camera_meta
            self._meta = camera_meta(self.pipe.cal, self.cfg.get("zones") or [], self.pipe.size,
                                     self.cfg["camera"].get("hfov_deg"), key[2])
            self._meta_key = key
        return self._meta

    def placement_changed(self):
        """Calibration / zones / rules changed: re-register now (not in up to 10 s)."""
        if self.robot is not None and hasattr(self.robot, "register_now"):
            self.robot.register_now()

    def hub_event(self, d) -> dict:
        """An event in the hub's camera_event shape: box [x, y, w, h] as 0..1 of the frame."""
        W, H = self.pipe.size
        x0, y0, x1, y1 = d["box"]
        g = d.get("ground")
        return {"t": "camera_event", "camera": self.camera_id(), "id": d["id"], "ts": d["ts"], "label": d["label"],
                "description": d.get("description"),
                "box": [round(x0 / W, 4), round(y0 / H, 4), round((x1 - x0) / W, 4), round((y1 - y0) / H, 4)],
                "ground": None if not g else {"x": g["x"], "y": g["y"], "frame": g.get("frame", "M")},
                "snapshot": f"/cameras/{self.camera_id()}/events/{d['id']}.jpg",
                "source_snapshot": d["snapshot"], "vision": d.get("vision"), "dispatch": d.get("dispatch"),
                **({"rule": d["rule"]} if d.get("rule") else {})}

    async def hub_events_ws(self, req):
        """Events for the hub (contract camera_event), newest state of each event on every change."""
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(req)
        self.hub_ws.add(ws)
        try:
            async for _ in ws:
                pass
        finally:
            self.hub_ws.discard(ws)
        return ws

    async def frame(self, req):
        if self.pipe.raw_jpeg is None:
            raise web.HTTPServiceUnavailable(text="no frame yet")
        return web.Response(body=self.pipe.raw_jpeg, content_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    async def api_status(self, req):
        return web.json_response(self.status())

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
        if req.method == "POST":
            patch = await req.json()
            patch = {k: v for k, v in patch.items() if k in self.EDITABLE}
            self.cfg.update(patch)
            if "zones" in patch:
                self.pipe.set_zones(self.cfg["zones"])
                self.placement_changed()
            if "vision" in patch:
                v = self.cfg["vision"]
                self.judge.enabled = bool(v.get("enabled"))
                self.judge.min_interval_s, self.judge.max_per_hour = v["min_interval_s"], v["max_per_hour"]
            if "detector" in patch and self.pipe._detector is not None and hasattr(self.pipe._detector, "min_confidence"):
                self.pipe._detector.min_confidence = self.cfg["detector"]["min_confidence"]
                pass  # labels are filtered per frame from the config (+ active rule labels)
            if "tag" in patch:
                self.pipe.tags.cfg = self.cfg["tag"]
            if "events" in patch:
                self.store.retention_days = float(self.cfg["events"]["retention_days"])
        return web.json_response({k: self.cfg.get(k) for k in self.EDITABLE + ("robot", "calibration")})

    async def api_calibration(self, req):
        if req.method == "DELETE":
            self.cfg.update({"calibration": None})
            self.pipe.set_calibration(None)
            self.placement_changed()
        cal = self.pipe.cal
        return web.json_response(None if cal is None else cal.to_dict())

    async def api_cal_manual(self, req):
        body = await req.json()
        try:
            cal = solve_homography(body["points"], self.pipe.size, frame=body.get("frame", "M"), map_name=body.get("map"))
        except (KeyError, ValueError) as e:
            return web.json_response({"ok": False, "reason": str(e)}, status=400)
        self.cfg.update({"calibration": cal.to_dict()})
        self.pipe.set_calibration(cal)
        self.placement_changed()
        return web.json_response({"ok": True, "calibration": cal.to_dict()})

    async def api_cal_tag(self, req):
        body = await req.json()
        a, tc = body.get("action"), self.pipe.tags
        if a == "start":
            if self.robot is None:
                return web.json_response({"ok": False, "reason": "no robot pose feed (robot.state_url)"}, status=400)
            tc.start()
            self.pending_cal = None
        elif a == "stop":
            tc.stop()
        elif a == "solve":
            hf = self.cfg["camera"].get("hfov_deg")
            import math
            f_known = self.pipe.size[0] / 2 / math.tan(math.radians(hf) / 2) if hf else None
            try:
                self.pending_cal = await asyncio.get_running_loop().run_in_executor(
                    None, tc.solve, self.robot.poses, self.pipe.size, f_known)
            except ValueError as e:
                return web.json_response({"ok": False, "reason": str(e)}, status=400)
            return web.json_response({"ok": True, "calibration": self.pending_cal.to_dict()})
        elif a == "apply":
            if self.pending_cal is None:
                return web.json_response({"ok": False, "reason": "solve first"}, status=400)
            self.cfg.update({"calibration": self.pending_cal.to_dict()})
            self.pipe.set_calibration(self.pending_cal)
            self.pending_cal = None
            self.placement_changed()
        else:
            return web.json_response({"ok": False, "reason": "action: start|stop|solve|apply"}, status=400)
        return web.json_response({"ok": True, "status": self.status()["tag_collect"]})

    async def api_ground(self, req):
        b = await req.json()
        return web.json_response(self.pipe.ground_of(float(b["u"]), float(b["v"])))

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
                                                                     [self.camera_id()])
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
        out = [self.hub_event(d) for d in self.store.list(500)
               if d.get("ts", 0) > since and (not cam or cam == self.camera_id())]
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
        r.add_static("/static/", WEB)

        async def on_startup(app):
            self.loop = asyncio.get_running_loop()
            if self.robot:
                await self.robot.start()
            self._bg = [asyncio.create_task(self._status_loop()), asyncio.create_task(self._prune_loop())]
            if self.robot and hasattr(self.robot, "register_loop") and self.cfg["robot"].get("register_camera"):
                self._bg.append(asyncio.create_task(self.robot.register_loop(self.camera_info)))
            self.pipe.start()

        async def on_cleanup(app):
            self.pipe.stop()
            for t in getattr(self, "_bg", []):
                t.cancel()
            if self.robot and hasattr(self.robot, "unregister") and self.cfg["robot"].get("register_camera"):
                await self.robot.unregister(self.camera_id())
            if self.robot:
                await self.robot.stop()

        app.on_startup.append(on_startup)
        app.on_cleanup.append(on_cleanup)
        return app
