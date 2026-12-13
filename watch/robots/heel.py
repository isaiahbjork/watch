"""Heel adapter: Isaiah Bjorklund's Unitree Go2 app + hub (Heel; DimOS plans the walking).

Talks to the hub's WebSocket API (no hub code is imported):

* Pose feed (read-only): connects as a viewer (`hello role:"viewer" lite:true`, so no LiDAR/grid frames) and reads
  `state` messages (10 Hz): `pose {x, y, z, yaw}` in odom, `vel`, `body_height`, and `map.T_M_odom` (M = Rz(yaw)
  odom + t). Poses go into a PoseBuffer in the map frame M (odom when the hub has no T_M_odom).
* Dispatch: connects as role "watch" (an external task source: the hub patch in docs/heel-hub.md lets it send only
  `agent_task` / `agent_cancel`) and sends
  `{"t":"agent_task", "id":"w-<event>", "chat":"watch-<event>", "text":"Watch camera ... saw ... at (x, y) ..."}`.
  The hub relays it to its Claude agent, which plans the trip with its own safety rules and drives through DimOS
  (or only plans, in Plan only mode). Watch follows the task through the hub's `agent_event` broadcasts
  (thinking / say / goal / seen / found / done / failed / cancelled).

Watch never sends move, goal, action or control messages.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from pathlib import Path

import aiohttp

from ..geometry import Pose4
from ..travel import describe
from .base import PoseBuffer, RobotAdapter, RobotPose

log = logging.getLogger("watch.heel")

FINAL = ("done", "failed", "cancelled")
LIVE_JOB_S = 1800.0  # a job not finished this long after it was sent is not live any more (lost final event)


def _clock(ts) -> str:
    return time.strftime("%H:%M:%S", time.localtime(float(ts)))


def _moving(motion: dict | None, vel_odom=None) -> str:
    """Direction of travel for a task / update text ("" when unknown)."""
    s = describe(motion)
    if not s:
        return ""
    if vel_odom is not None and math.hypot(*vel_odom) >= 0.1:
        s += f"; on your odom map ~{math.hypot(*vel_odom):.1f} m/s toward heading " \
             f"{math.degrees(math.atan2(vel_odom[1], vel_odom[0])):.0f} deg"
    return " Moving: " + s + "."


def task_text(event: dict, odom_xy, map_xy, map_name, accuracy_m) -> str:
    desc = event.get("description") or event.get("label") or "something"
    age = max(0, int(time.time() - event.get("ts", time.time())))
    where = f"about ({odom_xy[0]:.1f}, {odom_xy[1]:.1f}) in your odom frame"
    if map_xy is not None and map_name:
        where += f" (map '{map_name}': ({map_xy[0]:.1f}, {map_xy[1]:.1f}))"
    acc = f" Position accuracy is about +/-{accuracy_m:.1f} m and only holds for things standing on the ground." \
        if accuracy_m else " The position is only right for things standing on the ground."
    return (f"Watch camera '{event.get('camera', 'camera')}' saw {desc} ({event.get('label')}, "
            f"confidence {event.get('confidence', 0):.2f}) {age} s ago at {where}.{acc}{_moving(event.get('motion'))} "
            "Go and look there, then report what you see. Follow your normal safety rules; if it is a person, "
            "stop at a polite distance (2 m or more) and only look.")


def rule_task_text(rule, event, odom_xy, map_xy, map_name, accuracy_m, snapshot_url) -> str:
    """Contract v1.1: "Watch rule '<text>': <description> at (x,y) [snapshot]. Go photograph it and report." """
    desc = event.get("description") or event.get("label") or "something"
    if odom_xy is not None:
        where = f"at about ({odom_xy[0]:.1f}, {odom_xy[1]:.1f}) in your odom frame"
        if map_xy is not None and map_name:
            where += f" (map '{map_name}': ({map_xy[0]:.1f}, {map_xy[1]:.1f}))"
        if accuracy_m:
            where += f", +/-{accuracy_m:.1f} m, right only for things on the ground"
    else:
        where = f"in view of camera '{event.get('camera', 'camera')}' (not calibrated: position unknown)"
    snap = f" [snapshot {snapshot_url}]" if snapshot_url else ""
    return (f"Watch rule '{rule['text']}': {desc} {where}{snap}.{_moving(event.get('motion'))} Go photograph it and "
            "report. Follow your normal "
            "safety rules; if it is a person, stay 2 m or more away and only look.")


def update_text(event: dict, info: dict | None, odom_xy, map_xy, map_name, accuracy_m, snapshot_url,
                vel_odom=None) -> str:
    """Live update for a running job (go2live 12-13): a newer event (info None) or the track's "moving" / "left"
    update (info), with where and the direction of travel."""
    cam, label = event.get("camera", "camera"), event.get("label") or "thing"
    if info is None:
        head = f"Watch camera '{cam}' saw a {label} at {_clock(event.get('ts', time.time()))} (event {event.get('id')})"
        motion = event.get("motion")
    elif info.get("state") == "left":
        edge = info.get("exit_edge")
        when = _clock(float(info.get("ts") or time.time()) - float(info.get("seen_ago_s") or 0))
        head = (f"Watch camera '{cam}': the {label} of event {event.get('id')} LEFT its view "
                + (f"over the {edge} edge" if edge else "mid-frame (hidden behind something?)") + f", last seen {when}")
        motion = info.get("motion")
    else:
        head = f"Watch camera '{cam}': the {label} of event {event.get('id')} is still in view at " \
               f"{_clock(info.get('ts') or time.time())}"
        motion = info.get("motion")
    if odom_xy is not None:
        where = f", at about ({odom_xy[0]:.1f}, {odom_xy[1]:.1f}) in your odom frame"
        if map_xy is not None and map_name:
            where += f" (map '{map_name}': ({map_xy[0]:.1f}, {map_xy[1]:.1f}))"
        if accuracy_m:
            where += f", +/-{accuracy_m:.1f} m"
    else:
        where = " (camera not calibrated: position unknown)"
    snap = f" [snapshot {snapshot_url}]" if snapshot_url and info is None else ""
    return f"{head}{where}.{_moving(motion, vel_odom)}{snap}"


class HeelAdapter(RobotAdapter):
    name = "heel"

    def __init__(self, state_url: str = "", dispatch_url: str = "", role: str = "watch", code_file: str = "",
                 client_name: str = "Watch"):
        self.state_url, self.dispatch_url, self.role = state_url, dispatch_url, role
        self.code_file, self.client_name = code_file, client_name
        self.poses = PoseBuffer(keep_s=900.0)  # long enough to re-time a calibration walk
        self.T_M_odom: Pose4 | None = None
        self.map_name: str | None = None
        self.state_ok = False
        self.last_state_t: float | None = None
        self.agent: dict | None = None
        self._tasks: list[asyncio.Task] = []
        self._session: aiohttp.ClientSession | None = None
        self._dws = None  # dispatch websocket
        self._dlock = asyncio.Lock()
        self.ack: dict | None = None
        self._watchers: dict[str, callable] = {}  # task id -> on_update
        self._dispatch: dict[str, dict] = {}  # task id -> dispatch dict
        self.last_error: str | None = None
        self._reg_wake = asyncio.Event()

    # lifecycle -------------------------------------------------------------------------------------------
    async def start(self):
        self._session = aiohttp.ClientSession()
        if self.state_url:
            self._tasks.append(asyncio.create_task(self._state_loop()))

    async def stop(self):
        for t in self._tasks:
            t.cancel()
        if self._dws is not None:
            await self._dws.close()
        if self._session:
            await self._session.close()

    def status(self) -> dict:
        p = self.poses.latest()
        return {"kind": self.name, "state_url": self.state_url, "dispatch_url": self.dispatch_url or None,
                "state_ok": self.state_ok,
                "state_age_s": None if self.last_state_t is None else round(time.monotonic() - self.last_state_t, 2),
                "pose": None if p is None else {"x": round(p.x, 3), "y": round(p.y, 3), "yaw": round(p.yaw, 3),
                                                "frame": p.frame, "speed": round(p.speed, 2)},
                "map": self.map_name, "T_M_odom": None if self.T_M_odom is None else vars(self.T_M_odom),
                "dispatch_role": None if self.ack is None else self.ack.get("role"),
                "agent": self.agent, "last_error": self.last_error,
                "camera_registered": getattr(self, "registered", None),
                "register_status": getattr(self, "register_status", None)}

    # pose feed -------------------------------------------------------------------------------------------
    def on_state(self, m: dict, t_local: float | None = None) -> RobotPose | None:
        """Parse one hub state message into the pose buffer (public for tests)."""
        t_local = time.monotonic() if t_local is None else t_local
        self.last_state_t = t_local
        self.agent = m.get("agent")
        pose = m.get("pose") or {}
        try:
            x, y, z, yaw = (float(pose[k]) for k in ("x", "y", "z", "yaw"))
        except (KeyError, TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x, y, z, yaw)):
            return None
        mp = m.get("map") or {}
        T = Pose4.from_dict(mp.get("T_M_odom"))
        self.T_M_odom, self.map_name = T, mp.get("name")
        bh = m.get("body_height")
        ground_z = z - float(bh) if isinstance(bh, (int, float)) and math.isfinite(bh) else z - 0.30
        v = m.get("vel") or {}
        speed = math.hypot(float(v.get("vx") or 0), float(v.get("vy") or 0))
        wz = abs(float(v.get("wz") or 0))
        if T is not None:
            p = T.apply([x, y, z])
            gz = float(T.apply([x, y, ground_z])[2])
            rp = RobotPose(t_local, float(p[0]), float(p[1]), float(p[2]), yaw + T.yaw, gz, speed, wz, "M",
                           self.map_name, (x, y, z, yaw))
        else:
            rp = RobotPose(t_local, x, y, z, yaw, ground_z, speed, wz, "odom", None, (x, y, z, yaw))
        self.poses.add(rp)
        return rp

    async def _state_loop(self):
        backoff = 1.0
        while True:
            try:
                async with self._session.ws_connect(self.state_url, heartbeat=10) as ws:
                    await ws.send_str(json.dumps({"t": "hello", "role": "viewer", "name": self.client_name + " (pose)",
                                                  "lite": True}))
                    self.state_ok, backoff = True, 1.0
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        try:
                            m = json.loads(msg.data)
                        except ValueError:
                            continue
                        if m.get("t") == "state":
                            self.on_state(m)
                        elif m.get("t") == "agent_event" and not self.dispatch_url:
                            self._on_agent_event(m)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.last_error = f"state: {type(e).__name__}"
            self.state_ok = False
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 15.0)

    # dispatch --------------------------------------------------------------------------------------------
    def _code(self) -> str | None:
        import os
        if os.environ.get("WATCH_HUB_CODE"):  # set by the hub when it runs Watch (never on the command line)
            return os.environ["WATCH_HUB_CODE"].strip() or None
        if not self.code_file:
            return None
        try:
            return Path(self.code_file).expanduser().read_text().strip() or None
        except OSError:
            return None

    async def _dispatch_ws(self):
        if self._dws is not None and not self._dws.closed:
            return self._dws
        ws = await self._session.ws_connect(self.dispatch_url, heartbeat=10)
        hello = {"t": "hello", "role": self.role, "name": self.client_name, "lite": True}
        code = self._code()
        if code:
            hello["code"] = code
        await ws.send_str(json.dumps(hello))
        ack = None
        t_end = time.monotonic() + 5
        while time.monotonic() < t_end:
            msg = await ws.receive(timeout=max(0.1, t_end - time.monotonic()))
            if msg.type != aiohttp.WSMsgType.TEXT:
                break
            m = json.loads(msg.data)
            if m.get("t") == "hello_ack":
                ack = m
                break
        self.ack = ack
        if not ack or ack.get("role") != self.role:
            await ws.close()
            why = (" (the hub needs its pairing code: WATCH_HUB_CODE or robot.code_file)" if ack and
                   ack.get("code_required") and ack.get("code_ok") is not True else
                   " (old hub without the Watch patch? see docs/heel-hub.md)" if self.role == "watch" else "")
            raise RuntimeError(f"hub gave role {ack and ack.get('role')!r}, not {self.role!r}{why}")
        self._dws = ws
        self._tasks.append(asyncio.create_task(self._dispatch_reader(ws)))
        return ws

    async def _dispatch_reader(self, ws):
        try:
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                if m.get("t") == "agent_event":
                    self._on_agent_event(m)
                elif m.get("t") == "state":
                    self.on_state(m) if not self.state_url else None
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.last_error = f"dispatch: {type(e).__name__}"

    def _on_agent_event(self, m: dict):
        tid = m.get("id")
        d = self._dispatch.get(tid)
        if d is None:
            return
        kind = m.get("kind")
        entry = {"kind": kind, "text": (m.get("text") or "")[:400], "ts": m.get("ts") or time.time()}
        for k in ("x", "y", "found", "frame"):
            if m.get(k) is not None:
                entry[k] = m[k]
        d["log"] = (d.get("log") or [])[-40:] + [entry]
        if kind in FINAL:
            d["status"] = kind
            d["result"] = entry["text"]
        elif kind in ("goal", "seen", "found", "say", "tool", "thinking", "viewpoints"):
            d["status"] = "working"
        cb = self._watchers.get(tid)
        if cb:
            cb(dict(d))

    def to_odom(self, ground: dict) -> tuple[tuple[float, float], tuple[float, float] | None]:
        """Event ground point -> (odom xy, M xy or None)."""
        x, y = ground["x"], ground["y"]
        if ground.get("frame") == "M":
            if self.T_M_odom is None:
                raise RuntimeError("event is in the map frame but the hub reports no T_M_odom (map not localized)")
            o = self.T_M_odom.inverse().apply([x, y, 0.0])
            return (float(o[0]), float(o[1])), (x, y)
        return (x, y), None

    async def dispatch(self, event: dict, on_update, accuracy_m: float | None = None, rule: dict | None = None,
                       snapshot_url: str | None = None) -> dict:
        if not self.dispatch_url:
            return {"status": "failed", "robot": self.name, "reason": "dispatch is off (no robot.dispatch_url)"}
        g = event.get("ground")
        if not g and not rule:
            return {"status": "failed", "robot": self.name, "reason": "event has no ground point (calibrate first)"}
        tid = f"w-{event['id']}"
        try:
            async with self._dlock:
                ws = await self._dispatch_ws()
                odom_xy, map_xy = self.to_odom(g) if g else (None, None)
                if rule:
                    text = rule_task_text(rule, event, odom_xy, map_xy, self.map_name, accuracy_m, snapshot_url)
                else:
                    text = task_text(event, odom_xy, map_xy, self.map_name, accuracy_m)
                d = {"status": "sent", "robot": self.name, "task_id": tid, "text": text, "sent_ts": time.time(),
                     "odom": None if odom_xy is None else [round(odom_xy[0], 3), round(odom_xy[1], 3)], "log": [],
                     "label": event.get("label"), "event": event["id"], "chat": f"watch-{event['id']}", "updates": 0}
                if rule:
                    d["rule"] = rule["id"]
                self._dispatch[tid], self._watchers[tid] = d, on_update
                await ws.send_str(json.dumps({"t": "agent_task", "id": tid, "chat": f"watch-{event['id']}",
                                              "text": text}))
        except Exception as e:
            self.last_error = f"dispatch: {e}"
            return {"status": "failed", "robot": self.name, "task_id": tid, "reason": str(e)[:200]}
        return dict(d)

    def live_job(self) -> dict | None:
        """The newest dispatch job that has not ended (sent / working, sent < LIVE_JOB_S ago), else None."""
        now = time.time()
        live = [d for d in self._dispatch.values() if d.get("status") in ("sent", "working")
                and now - float(d.get("sent_ts") or 0) < LIVE_JOB_S]
        return max(live, key=lambda d: d["sent_ts"]) if live else None

    def _vel_odom(self, motion: dict | None):
        g = (motion or {}).get("ground_v")
        if not g:
            return None
        if g.get("frame") == "M":
            if self.T_M_odom is None:
                return None
            inv = self.T_M_odom.inverse()
            a, b = inv.apply([0.0, 0.0, 0.0]), inv.apply([g["vx"], g["vy"], 0.0])
            return float(b[0] - a[0]), float(b[1] - a[1])
        return float(g["vx"]), float(g["vy"])

    async def update(self, job: dict, event: dict, info: dict | None, accuracy_m: float | None = None,
                     snapshot_url: str | None = None) -> dict:
        """Live news for a running job: `agent_task` with `update: true` (the hub forwards it to the job as a
        watch_update and never starts a task from it)."""
        g = (info or {}).get("ground") or event.get("ground")
        try:
            odom_xy, map_xy = self.to_odom(g) if g else (None, None)
        except RuntimeError:
            odom_xy, map_xy = None, None
        motion = (info or {}).get("motion") if info is not None else event.get("motion")
        text = update_text(event, info, odom_xy, map_xy, self.map_name, accuracy_m, snapshot_url,
                           vel_odom=self._vel_odom(motion))
        job["updates"] = int(job.get("updates") or 0) + 1
        uid = f"{job['task_id']}-u{job['updates']}"
        try:
            async with self._dlock:
                ws = await self._dispatch_ws()
                await ws.send_str(json.dumps({"t": "agent_task", "id": uid, "chat": job.get("chat"), "text": text,
                                              "update": True}))
        except Exception as e:
            self.last_error = f"update: {e}"
            return {"status": "failed", "reason": str(e)[:200]}
        job["log"] = (job.get("log") or [])[-40:] + [{"kind": "update", "text": text[:400], "ts": time.time()}]
        return {"status": "sent", "id": uid, "text": text}

    # camera registration (brief "External cameras" v1) ----------------------------------------------------
    def _http_base(self) -> str | None:
        url = self.state_url or self.dispatch_url
        if not url:
            return None
        return url.replace("ws://", "http://").replace("wss://", "https://").rsplit("/ws", 1)[0]

    async def register_loop(self, info_fn, every_s: float = 10.0):
        """POST /cameras/register for each camera every `every_s` (the hub forgets cameras on restart; cheap: the
        hub keeps its puller), and at once after register_now(). info_fn() -> one info dict or a list of them."""
        base = self._http_base()
        while base:
            infos = info_fn()
            infos = infos if isinstance(infos, list) else [infos]
            ok, st = True, None
            for info in infos:
                try:
                    async with self._session.post(base + "/cameras/register", json=info,
                                                  timeout=aiohttp.ClientTimeout(total=5)) as r:
                        ok, st = ok and r.status < 300, r.status
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    ok, st = False, type(e).__name__
            self.registered, self.register_status = ok, st
            self._reg_wake.clear()
            try:
                await asyncio.wait_for(self._reg_wake.wait(), every_s)
            except asyncio.TimeoutError:
                pass

    def register_now(self):
        """Re-register at once (calibration, zones or rules changed: the hub's meta follows)."""
        self._reg_wake.set()

    async def unregister(self, cam_id: str):
        base = self._http_base()
        if not base or self._session is None or self._session.closed:
            return
        try:
            async with self._session.delete(f"{base}/cameras/{cam_id}", timeout=aiohttp.ClientTimeout(total=3)):
                pass
        except Exception:
            pass

    async def cancel(self, event: dict) -> dict:
        tid = f"w-{event['id']}"
        if self._dws is None or self._dws.closed:
            return {"ok": False, "reason": "not connected"}
        await self._dws.send_str(json.dumps({"t": "agent_cancel"}))
        return {"ok": True}
