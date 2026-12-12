import asyncio
import time

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from watch.config import Config
from watch.events import Event, EventStore
from watch.pipeline import Pipeline
from watch.server import App
from watch.sources import SynthSource
from watch.synth import default_camera


class FakeRobot:
    def __init__(self):
        from watch.robots.base import PoseBuffer
        self.poses = PoseBuffer()
        self.sent = []
        self.state_url = ""

    async def start(self): ...

    async def stop(self): ...

    def status(self):
        return {"kind": "fake", "state_ok": True, "pose": None, "map": None, "dispatch_url": "x"}

    async def dispatch(self, ev, on_update, accuracy_m=None, rule=None, snapshot_url=None):
        self.sent.append((ev, accuracy_m))
        on_update({"status": "working", "log": [{"kind": "say", "text": "on my way"}]})
        return {"status": "sent", "robot": "fake", "task_id": "w-" + ev["id"]}

    async def cancel(self, ev):
        return {"ok": True}


def make(tmp_path, robot=None, **cfg):
    c = Config(tmp_path / "config.json", overrides={"detector": {"kind": "motion"}, **cfg})
    store = EventStore(tmp_path / "ev")
    pipe = Pipeline(c, lambda: SynthSource(fps=20, frames=40), robot=robot)
    return App(c, pipe, store, robot), store


def run(coro):
    return asyncio.run(coro)


def test_status_manual_calibration_and_config(tmp_path):
    async def go():
        app, store = make(tmp_path)
        async with TestClient(TestServer(app.make_app())) as cl:
            st = await (await cl.get("/api/status")).json()
            assert st["privacy"]["recording"] is False and st["calibration"] is None
            cam = default_camera()
            pts = [[*cam.ground_to_pixel(x, y), x, y] for x, y in [(3, 0), (9, 0), (9, 6), (3, 6), (6, 3)]]
            r = await (await cl.post("/api/calibration/manual", json={"points": pts})).json()
            assert r["ok"] and r["calibration"]["n"] == 5
            u, v = cam.ground_to_pixel(5, 2)
            g = await (await cl.post("/api/ground", json={"u": u, "v": v})).json()
            assert abs(g["x"] - 5) < 0.02 and abs(g["y"] - 2) < 0.02
            # config survives a restart
            z = [{"name": "street", "kind": "exclude", "points": [[0, 0], [0.2, 0], [0.2, 0.2]]}]
            await cl.post("/api/config", json={"zones": z, "robot": {"dispatch_url": "ws://evil"}})
            again = Config(tmp_path / "config.json")
            assert again["zones"] == z and again["calibration"]["kind"] == "homography"
            assert again["robot"]["dispatch_url"] == ""  # robot settings are not editable over the API
            bad = await cl.post("/api/calibration/manual", json={"points": pts[:3]})
            assert bad.status == 400
    run(go())


def test_manual_and_auto_dispatch(tmp_path):
    async def go():
        robot = FakeRobot()
        app, store = make(tmp_path, robot=robot)
        async with TestClient(TestServer(app.make_app())) as cl:
            ev = Event("yard", "person", 0.9, [0, 0, 10, 10], [5, 10], {"x": 1.0, "y": 2.0, "frame": "M", "map": None})
            app._on_event_thread(ev, np.zeros((20, 20, 3), np.uint8))
            await asyncio.sleep(0.1)
            assert robot.sent == []  # manual mode: nothing goes out on its own
            r = await (await cl.post(f"/api/events/{ev.id}/dispatch")).json()
            assert r["status"] == "sent" and len(robot.sent) == 1
            d = store.get(ev.id)
            assert d["dispatch"]["status"] == "sent"
            # auto + armed label (no Claude check on): goes out once, then cooldown
            await cl.post("/api/config", json={"dispatch": {"mode": "auto", "armed_labels": ["person"], "cooldown_s": 60}})
            for _ in range(2):
                e2 = Event("yard", "person", 0.9, [0, 0, 10, 10], [5, 10], {"x": 3.0, "y": 2.0, "frame": "M", "map": None})
                app._on_event_thread(e2, np.zeros((20, 20, 3), np.uint8))
                await asyncio.sleep(0.1)
            assert len(robot.sent) == 2
            e3 = Event("yard", "cat", 0.9, [0, 0, 10, 10], [5, 10], {"x": 3.0, "y": 2.0, "frame": "M", "map": None})
            assert app.armed(e3.to_dict()) == (False, "label cat not armed")
            # off: refused
            await cl.post("/api/config", json={"dispatch": {"mode": "off"}})
            r = await (await cl.post(f"/api/events/{ev.id}/dispatch")).json()
            assert r["status"] == "failed"
            snap = await cl.get(f"/snapshots/{ev.id}.jpg")
            assert snap.status == 200
            assert (await cl.get("/snapshots/..%2Fconfig.jpg")).status in (400, 404)
    run(go())


def test_pipeline_runs_from_synth_source(tmp_path):
    async def go():
        app, store = make(tmp_path, camera={"warmup_s": 0, "detect_fps": 20})
        async with TestClient(TestServer(app.make_app())) as cl:
            t0 = time.monotonic()
            while app.pipe.stats["frames"] < 20 and time.monotonic() - t0 < 10:
                await asyncio.sleep(0.1)
            assert app.pipe.stats["frames"] >= 20
            r = await cl.get("/frame.jpg")
            assert r.status == 200 and (await r.read())[:2] == b"\xff\xd8"
    run(go())


def test_hub_camera_contract_shapes(tmp_path):
    async def go():
        app, store = make(tmp_path, camera={"warmup_s": 0, "name": "Side Yard"})
        async with TestClient(TestServer(app.make_app())) as cl:
            info = app.camera_info()
            assert info["id"] == "watch-side-yard" and "/video.mjpeg?camera=watch-side-yard" in info["source_url"]
            assert "/hub/events?camera=watch-side-yard" in info["events_url"] and info["calibrated"] is False
            assert info["meta"] == {"rules_active": 0}  # v1.2: uncalibrated = no pose/footprint
            ws = await cl.ws_connect("/hub/events")
            await asyncio.sleep(0.05)
            ev = Event("Side Yard", "cat", 0.8, [960, 540, 1056, 648], [1008, 648], {"x": 1.0, "y": 2.0, "frame": "M", "map": None})
            app._on_event_thread(ev, np.zeros((20, 20, 3), np.uint8))
            m = await ws.receive_json(timeout=3)
            assert m["t"] == "camera_event" and m["camera"] == "watch-side-yard" and m["id"] == ev.id
            assert m["box"] == [0.5, 0.5, 0.05, 0.1] and m["ground"] == {"x": 1.0, "y": 2.0, "frame": "M"}
            assert m["snapshot"] == f"/cameras/watch-side-yard/events/{ev.id}.jpg"
            await ws.close()
            r = await cl.get("/video.mjpeg")
            chunk = await r.content.readexactly(64)
            assert chunk.startswith(b"--frame") and b"image/jpeg" in chunk
            r.close()
    run(go())
