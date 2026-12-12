import math
import time

import cv2
import numpy as np

from watch.config import DEFAULTS, _merge
from watch.events import EventStore
from watch.motion import MotionGate, merge_boxes
from watch.pipeline import Pipeline
from watch.robots.base import PoseBuffer, RobotPose
from watch.synth import Yard, default_camera, paste_on_ground
from watch.tracker import Tracker
from watch.detector import Box
from watch.zones import redact, watch_mask


def test_detector_finds_cat(dfine, cat):
    boxes = dfine.detect(cat)
    assert boxes and boxes[0].label == "cat" and boxes[0].confidence > 0.5


def test_motion_gate_and_mask():
    yard = Yard(default_camera())
    g = MotionGate(warmup_frames=3)
    for _ in range(5):
        assert g.regions(yard.frame()) == []
    f = yard.frame()
    cv2.rectangle(f, (1000, 600), (1100, 760), (0, 0, 255), -1)
    r = g.regions(f)
    assert len(r) == 1 and r[0][0] <= 1000 + 20 and r[0][2] >= 1100 - 20
    # an exclude zone over the same place hides it
    m = watch_mask([{"kind": "exclude", "points": [[0.5, 0.5], [0.6, 0.5], [0.6, 0.75], [0.5, 0.75]]}], (1920, 1080))
    g2 = MotionGate(warmup_frames=3)
    g2.set_mask(m)
    for _ in range(5):
        g2.regions(yard.frame())
    assert g2.regions(f) == []


def test_merge_boxes():
    assert merge_boxes([(0, 0, 10, 10), (12, 0, 20, 10), (100, 100, 110, 110)], gap=5) in (
        [(100, 100, 110, 110), (0, 0, 20, 10)], [(0, 0, 20, 10), (100, 100, 110, 110)])


def test_tracker_keeps_id_at_5fps():
    tr = Tracker()
    ids = set()
    for i in range(6):  # small object moving ~1 box width per frame
        b = Box("cat", 0.8, 100 + 30 * i, 100, 130 + 30 * i, 130)
        ids |= {t.id for t in tr.update([b], i * 0.2)}
    assert ids == {1}


def test_redact_blacks_out_exclude_only():
    f = np.full((100, 200, 3), 200, np.uint8)
    z = [{"kind": "exclude", "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}, {"kind": "include", "points": [[0.5, 0], [1, 0], [1, 1]]}]
    out = redact(f, z)
    assert out[50, 20].sum() == 0 and out[50, 180].sum() == 600 and f[50, 20].sum() == 600


class FakeRobot:
    def __init__(self):
        self.poses = PoseBuffer()


def _cfg(cal, zones=()):
    c = _merge(DEFAULTS, {"calibration": cal.to_dict(), "zones": list(zones)})
    c["events"]["cooldown_s"] = 0
    return c


def _run_scene(pipe, cat, path, cam, yard):
    evs = []
    for i in range(8):  # background
        pipe.process(i * 0.25, yard.frame())
    for j, (x, y) in enumerate(path):
        f = yard.frame()
        paste_on_ground(f, cam, cat, x, y, 0.35)
        evs += pipe.process((8 + j) * 0.25, f)
    return evs


def test_end_to_end_event_ground_point(tmp_path, dfine, cat):
    cam = default_camera()
    yard = Yard(cam)
    store = EventStore(tmp_path / "ev")
    got = []
    pipe = Pipeline(_cfg(cam, zones=[{"kind": "exclude", "name": "street", "points": [[0, 0], [0.2, 0], [0.2, 0.2], [0, 0.2]]}]),
                    None, detector=dfine, on_event=lambda ev, snap: got.append(store.add(ev, snap)))
    path = [(5.0 + 0.15 * k, 2.0) for k in range(6)]
    evs = _run_scene(pipe, cat, path, cam, yard)
    assert len(evs) == 1, evs
    e = evs[0]
    assert e["label"] == "cat"
    # raised on the 2nd detector sighting (min_hits 2; the detector runs at <= 2 Hz): compare with the nearest
    # true position on the path
    err = min(math.hypot(e["ground"]["x"] - tx, e["ground"]["y"] - ty) for tx, ty in path)
    assert err < 0.10, (e["ground"], path)
    snap = cv2.imread(str(store.snap / f"{e['id']}.jpg"))
    assert snap is not None and snap[50, 50].max() < 30  # exclude zone blacked out on disk
    assert store.list()[0]["id"] == e["id"]


def test_robot_itself_is_not_an_event(tmp_path, dfine, cat):
    cam = default_camera()
    yard = Yard(cam)
    robot = FakeRobot()
    pipe = Pipeline(_cfg(cam), None, detector=dfine, robot=robot)
    now = time.monotonic()
    robot.poses.add(RobotPose(now, 5.3, 2.0, 0.3, 0.0, 0.0, 0.0, 0.0, "M"))
    evs = _run_scene(pipe, cat, [(5.0 + 0.15 * k, 2.0) for k in range(4)], cam, yard)
    assert evs == [] and pipe.stats["robot_suppressed"] == 1


def test_retention_prunes(tmp_path):
    from watch.events import Event
    store = EventStore(tmp_path / "ev", retention_days=1)
    old = Event("c", "cat", 0.9, [0, 0, 1, 1], [0, 1], None, ts=time.time() - 3 * 86400)
    new = Event("c", "cat", 0.9, [0, 0, 1, 1], [0, 1], None)
    img = np.zeros((10, 10, 3), np.uint8)
    store.add(old, img)
    store.add(new, img)
    p = store.snap / f"{old.id}.jpg"
    import os
    os.utime(p, (time.time() - 3 * 86400,) * 2)
    assert store.prune() == 1
    assert [d["id"] for d in store.list()] == [new.id]
    assert len(EventStore(tmp_path / "ev", retention_days=1).list()) == 1


def test_robot_recognised_by_its_tag_without_calibration(tmp_path):
    """No calibration, no pose: a detection whose box contains the robot's tag is the robot (D-FINE may call the
    Go2 a dog). A fake detector boxes whatever moved."""
    from watch.geometry import Pose4, TagMount
    from watch.synth import draw_robot

    class BoxMotion:
        name, last_ms = "fake", 1.0

        def detect(self, crop):
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            ys, xs = np.nonzero((g > 200) | (g < 40))  # the tag paper/ink and the grey body edges
            if len(xs) < 20:
                return []
            return [Box("dog", 0.8, xs.min() - 30.0, ys.min() - 30.0, xs.max() + 30.0, ys.max() + 30.0)]

    cam = default_camera()
    yard = Yard(cam)
    c = _merge(DEFAULTS, {})
    c["events"]["cooldown_s"] = 0
    pipe = Pipeline(c, None, detector=BoxMotion())
    for i in range(8):
        pipe.process(i * 0.25, yard.frame())
    evs = []
    for j in range(6):
        f = yard.frame()
        draw_robot(f, cam, Pose4(4.0 + 0.15 * j, 2.0, 0.30, 0.0), TagMount(size=0.18))
        evs += pipe.process((8 + j) * 0.25, f)
    assert evs == [] and pipe.stats["robot_suppressed"] == 1
