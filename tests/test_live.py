"""go2live 12-13: direction of travel per track, track updates, live updates to a running dispatch job, /api/detect."""
import asyncio
import json
import time

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from watch.config import Config
from watch.detector import Box
from watch.events import Event, EventStore
from watch.pipeline import Pipeline, _edge_of
from watch.robots.heel import HeelAdapter, update_text
from watch.server import App
from watch.sources import SynthSource
from watch.tracker import Tracker
from watch.travel import describe, motion_of

W, H = 1280, 720


def test_motion_left_to_right_with_ground_velocity():
    path = [(t, 40 + 200 * t, 400, 40 + 200 * t, 600) for t in (0.0, 0.5, 1.0, 1.5, 2.0)]
    m = motion_of(path, (W, H), ground_of=lambda u, v: {"x": u / 100.0, "y": 1.0, "frame": "M"})
    assert m["entered_from"] == "left" and m["heading_to"] == "right"
    assert abs(m["vx_px_s"] - 200) < 1 and abs(m["vy_px_s"]) < 1e-6 and m["span_s"] == 2.0
    assert abs(m["ground_v"]["vx"] - 2.0) < 0.01 and m["ground_v"]["frame"] == "M"
    s = describe(m)
    assert "entered from the left edge" in s and "toward the right edge" in s and "2.0 m/s" in s


def test_motion_standing_and_mid_frame():
    path = [(0.0, 640, 360, 640, 500), (1.0, 645, 360, 645, 500)]
    m = motion_of(path, (W, H))
    assert m["entered_from"] == "mid-frame" and m["heading_to"] == "standing" and "ground_v" not in m
    assert motion_of(path[:1], (W, H)) is None


def test_motion_heading_up_toward_top_edge():
    path = [(0.0, 600, 700, 600, 719), (1.0, 610, 500, 610, 600)]
    m = motion_of(path, (W, H))
    assert m["entered_from"] == "bottom" and m["heading_to"] == "top"


def test_tracker_keeps_path_and_reports_ended_tracks():
    tr = Tracker(max_age_s=1.0)
    for k in range(4):
        tr.update([Box("person", 0.9, 100 + 50 * k, 100, 200 + 50 * k, 400)], k * 0.5)
    t0 = tr.tracks[0]
    assert len(t0.path) == 4 and t0.path[-1][1] == 300
    tr.update([], 1.5)
    assert tr.ended == []
    tr.update([], 3.0)
    assert tr.ended == [t0] and tr.tracks == []


def test_edge_of_last_box():
    assert _edge_of(Box("person", 0.9, 1200, 100, 1279, 500), (W, H)) == "right"
    assert _edge_of(Box("person", 0.9, 0, 100, 80, 500), (W, H)) == "left"
    assert _edge_of(Box("person", 0.9, 500, 100, 700, 500), (W, H)) is None


class StepDetector:
    """A person walking right 60 px per detector run."""
    name, last_ms = "fake", 1.0

    def __init__(self):
        self.k = 0

    def detect(self, bgr):
        x = 20 + 60 * self.k
        self.k += 1
        return [Box("person", 0.9, x, 200, x + 120, 600)] if x < W else []


def test_pipeline_event_carries_motion_and_track_updates(tmp_path):
    c = Config(tmp_path / "config.json", overrides={"camera": {"size": [W, H], "fps": 4, "detect_fps": 4},
                                                     "detector": {"max_hz": 4}, "events": {"track_update_s": 1.0}})
    events, updates = [], []
    p = Pipeline(c, lambda: None, detector=StepDetector(), on_event=lambda ev, snap: events.append(ev),
                 on_track=lambda eid, info: updates.append((eid, info)))
    p.motion.regions = lambda frame: [(0, 0, W, H)]
    frame = np.zeros((H, W, 3), np.uint8)
    t = 0.0
    for _ in range(8):
        p.process(t, frame)
        t += 0.3
    assert len(events) == 1
    ev = events[0]
    assert ev.motion and ev.motion["entered_from"] == "left" and ev.motion["heading_to"] == "right"
    assert "entered from the left edge" in ev.description
    moving = [u for u in updates if u[1]["state"] == "moving"]
    assert moving and all(u[0] == ev.id for u in moving) and moving[-1][1]["motion"]["heading_to"] == "right"
    p._detector = type("Gone", (), {"name": "x", "last_ms": 0, "detect": lambda self, b: []})()
    for _ in range(14):  # unseen > the tracker's max age: it left
        p.process(t, frame)
        t += 0.3
    left = [u for u in updates if u[1]["state"] == "left"]
    assert len(left) == 1 and left[0][0] == ev.id


class LiveRobot:
    def __init__(self):
        from watch.robots.base import PoseBuffer
        self.poses = PoseBuffer()
        self.state_url = ""
        self.job = None
        self.sent, self.updates = [], []

    async def start(self): ...

    async def stop(self): ...

    def status(self):
        return {"kind": "fake"}

    def live_job(self):
        return self.job

    async def dispatch(self, ev, on_update, accuracy_m=None, rule=None, snapshot_url=None):
        self.sent.append(ev)
        return {"status": "sent", "task_id": "w-" + ev["id"]}

    async def update(self, job, event, info, accuracy_m=None, snapshot_url=None):
        self.updates.append((event, info))
        return {"status": "sent"}

    async def cancel(self, ev):
        return {"ok": True}


def _ev(label="person", x=3.0):
    return Event("yard", label, 0.9, [0, 0, 10, 10], [5, 10], {"x": x, "y": 2.0, "frame": "M", "map": None})


def test_live_updates_go_to_the_running_job_from_the_same_camera(tmp_path):
    async def go():
        robot = LiveRobot()
        c = Config(tmp_path / "config.json", overrides={"detector": {"kind": "motion"}})
        app = App(c, Pipeline(c, lambda: SynthSource(fps=20, frames=4), robot=robot), EventStore(tmp_path / "ev"),
                  robot)
        async with TestClient(TestServer(app.make_app())):
            app.cfg["dispatch"]["mode"] = "auto"
            app.cfg["dispatch"]["armed_labels"] = ["person"]
            app.cfg["dispatch"]["cooldown_s"] = 0
            first = _ev()
            zero = np.zeros((20, 20, 3), np.uint8)
            app._on_event_thread(first, zero)  # no job yet: auto dispatch
            await asyncio.sleep(0.1)
            assert len(robot.sent) == 1 and robot.updates == []
            robot.job = {"label": "person", "event": first.id, "task_id": "w-" + first.id, "status": "working"}
            e2 = _ev(x=4.0)
            app._on_event_thread(e2, zero)  # same camera, seconds later: live news, no second dispatch
            await asyncio.sleep(0.1)
            assert len(robot.updates) == 1 and robot.updates[0][0]["id"] == e2.id and robot.updates[0][1] is None
            assert len(robot.sent) == 1
            app._on_event_thread(_ev(x=5.0), zero)  # within LIVE_FWD_S on this camera: dropped
            await asyncio.sleep(0.1)
            assert len(robot.updates) == 1 and len(robot.sent) == 1
            # the track of e2 walked out of view: "left" always goes through
            await app._after_track(e2.id, {"state": "left", "exit_edge": "right", "label": "person",
                                           "motion": {"entered_from": "left", "heading_to": "right", "speed_px_s": 90,
                                                      "vx_px_s": 90, "vy_px_s": 0, "span_s": 3}, "ts": time.time()})
            assert len(robot.updates) == 2 and robot.updates[1][1]["state"] == "left"
            assert app.store.get(e2.id)["last_seen"]["exit_edge"] == "right"
            # another label: not news for a person job
            app._on_event_thread(_ev("cat"), zero)
            await asyncio.sleep(0.1)
            assert len(robot.updates) == 2
            # the job ended: a new person event dispatches again
            robot.job = None
            app._on_event_thread(_ev(x=6.0), zero)
            await asyncio.sleep(0.1)
            assert len(robot.sent) == 2
    asyncio.run(go())


def test_update_text_and_heel_update_message():
    async def go():
        a = HeelAdapter(dispatch_url="ws://hub/ws")
        sent = []

        class WS:
            closed = False

            async def send_str(self, s):
                sent.append(json.loads(s))

        async def fake_ws():
            return WS()
        a._dispatch_ws = fake_ws
        assert a.live_job() is None
        a._dispatch["w-e1"] = {"status": "working", "task_id": "w-e1", "sent_ts": time.time(), "label": "person",
                               "event": "e1", "chat": "watch-e1"}
        a._dispatch["w-e0"] = {"status": "done", "task_id": "w-e0", "sent_ts": time.time(), "label": "person"}
        job = a.live_job()
        assert job["task_id"] == "w-e1"
        ev = {"id": "e2", "camera": "Back yard", "label": "person", "ts": time.time(),
              "ground": {"x": 1.0, "y": 2.0, "frame": "odom"},
              "motion": {"entered_from": "left", "heading_to": "right", "speed_px_s": 120, "vx_px_s": 120,
                         "vy_px_s": 0, "span_s": 2, "ground_v": {"vx": 1.0, "vy": 0.0, "speed_m_s": 1.0,
                                                                 "frame": "odom"}}}
        r = await a.update(job, ev, None, snapshot_url="/cameras/watch-back-yard/events/e2.jpg")
        assert r["status"] == "sent" and sent[-1]["update"] is True and sent[-1]["id"] == "w-e1-u1"
        assert sent[-1]["chat"] == "watch-e1"
        txt = sent[-1]["text"]
        assert "Back yard" in txt and "(1.0, 2.0)" in txt and "toward the right edge" in txt and "heading 0 deg" in txt
        left = update_text(ev, {"state": "left", "exit_edge": "right", "ts": time.time(), "seen_ago_s": 1,
                                "motion": ev["motion"]}, (1.0, 2.0), None, None, None, None)
        assert "LEFT its view over the right edge" in left
        a._dispatch["w-e1"]["sent_ts"] = time.time() - 4000
        assert a.live_job() is None
    asyncio.run(go())


def test_api_detect(tmp_path, dfine, cat):
    async def go():
        import cv2
        c = Config(tmp_path / "config.json")
        app = App(c, Pipeline(c, lambda: SynthSource(fps=20, frames=4)), EventStore(tmp_path / "ev"), None)
        app._det = dfine
        async with TestClient(TestServer(app.make_app())) as cl:
            jpg = cv2.imencode(".jpg", cat)[1].tobytes()
            r = await (await cl.post("/api/detect?labels=cat", data=jpg)).json()
            assert r["w"] == cat.shape[1] and r["boxes"] and r["boxes"][0]["label"] == "cat"
            r = await (await cl.post("/api/detect?labels=person", data=jpg)).json()
            assert r["boxes"] == []
            assert (await cl.post("/api/detect", data=b"nope")).status == 400
    asyncio.run(go())
