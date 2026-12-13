import asyncio
import json
from datetime import datetime
from types import SimpleNamespace as NS

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from watch.events import Event
from watch.rules import Rules, keyword_derive

NOW = datetime(2026, 12, 12, 13, 0, 0)


class FakeClaude:
    """Answers the derive call (schema has 'labels') and the judge call (schema has 'match')."""

    def __init__(self, match=True):
        self.calls, self.match = [], match
        self.messages = NS(create=self.create)

    def create(self, **kw):
        self.calls.append(kw)
        props = kw["output_config"]["format"]["schema"]["properties"]
        if "labels" in props:
            out = {"labels": ["person", "not-a-coco-label"], "active_from": "2026-12-12T13:00:00",
                   "active_until": "2026-12-13T00:00:00", "action": "dispatch",
                   "summary": "No one in the side yard today; send the dog to photograph them."}
        else:
            out = {"match": self.match, "line": "A person standing on the gravel near the wall"}
        return NS(stop_reason="end_turn", content=[NS(type="text", text=json.dumps(out))])


TEXT = "nobody should be in the side yard today; if someone is, send the dog to photograph them"


def test_keyword_fallback():
    d = keyword_derive(TEXT, NOW)
    assert d["labels"] == ["person"] and d["action"] == "dispatch"
    assert d["active_until"] == "2026-12-13T00:00:00"
    d2 = keyword_derive("tell me if a cat shows up", NOW)
    assert d2["labels"] == ["cat"] and d2["action"] == "notify" and d2["active_until"] is None


def test_create_with_claude_persist_expire(tmp_path):
    clock = {"now": NOW}
    fc = FakeClaude()
    r = Rules(tmp_path / "rules.json", client=fc, now=lambda: clock["now"])
    rule = r.add({"text": TEXT, "created_by": "agent"}, ["watch-side-yard"])
    assert rule["labels"] == ["person"] and rule["action"] == "dispatch" and rule["derived_by"] == "claude"
    assert rule["active"] and rule["cooldown_s"] == 300 and rule["created_by"] == "agent"
    assert fc.calls[0]["model"] == "claude-opus-5-5"
    again = Rules(tmp_path / "rules.json", client=fc, now=lambda: clock["now"])
    assert [x["id"] for x in again.listing()] == [rule["id"]] and again.labels() == {"person"}
    clock["now"] = datetime(2026, 12, 13, 0, 0, 1)  # after midnight: listed, not active
    assert again.listing()[0]["active"] is False and again.labels() == set()
    clock["now"] = datetime(2026, 12, 14, 1, 0, 0)  # a day later: still saved, not active
    assert again.listing()[0]["active"] is False
    # switching it on makes it active now, with no end
    on = again.set_enabled(again.listing()[0]["id"], True)
    assert on["active"] is True and on["active_until"] is None and again.labels()


def test_candidates_label_camera_cooldown(tmp_path):
    r = Rules(tmp_path / "rules.json", client=FakeClaude(), now=lambda: NOW)
    rule = r.add({"text": TEXT, "action": "notify", "cooldown_s": 60}, ["cam-a"])
    ev = {"label": "person", "box": [0, 0, 10, 10], "foot": [5, 10]}
    assert [c["id"] for c in r.candidates(ev, "cam-a")] == [rule["id"]]
    assert r.candidates({**ev, "label": "cat"}, "cam-a") == []
    r2 = r.add({"text": "cats on cam b", "cameras": ["cam-b"], "labels": ["cat"]}, ["cam-a"])
    assert r.candidates({**ev, "label": "cat"}, "cam-a") == [] and r.candidates({**ev, "label": "cat"}, "cam-b")[0]["id"] == r2["id"]
    r.fired(rule["id"])
    assert r.candidates(ev, "cam-a") == []  # cooldown
    assert r.delete(rule["id"]) and not r.delete(rule["id"])


def test_cooldown_is_per_camera(tmp_path):
    """A rule that fired on cam-a still fires for a sighting on cam-b (the intruder moved camera to camera)."""
    r = Rules(tmp_path / "rules.json", client=FakeClaude(), now=lambda: NOW)
    rule = r.add({"text": TEXT, "action": "dispatch", "cooldown_s": 300}, ["cam-a", "cam-b"])
    ev = {"label": "person", "box": [0, 0, 10, 10], "foot": [5, 10]}
    r.fired(rule["id"], "cam-a")
    assert r.candidates(ev, "cam-a") == []
    assert [c["id"] for c in r.candidates(ev, "cam-b")] == [rule["id"]]


def test_rule_fires_notify_and_dispatch_through_the_app(tmp_path):
    from tests.test_server import FakeRobot, make

    async def go():
        robot = FakeRobot()
        app, store = make(tmp_path, robot=robot)
        app.rules._client = FakeClaude(match=True)
        app.rules._now = lambda: NOW
        async with TestClient(TestServer(app.make_app())) as cl:
            r = await (await cl.post("/rules", json={"text": TEXT})).json()
            rule = r["rule"]
            assert rule["action"] == "dispatch" and "person" in app.pipe.extra_labels
            assert (await (await cl.get("/rules")).json())["rules"][0]["id"] == rule["id"]
            assert app.camera_info()["rules_active"] == 1 and app.camera_info()["watch_url"].startswith("http://127.0.0.1:")
            hub = await cl.ws_connect("/hub/events")
            await asyncio.sleep(0.05)
            ev = Event("yard", "person", 0.9, [900, 400, 1000, 640], [950, 640], {"x": 3.0, "y": 1.0, "frame": "M", "map": None})
            app._on_event_thread(ev, np.zeros((1080, 1920, 3), np.uint8))
            msgs = []
            for _ in range(4):
                m = await hub.receive_json(timeout=3)
                msgs.append(m)
                if m.get("rule"):
                    break
            fired = [m for m in msgs if m.get("rule")]
            assert fired and fired[0]["rule"]["id"] == rule["id"] and "gravel" in fired[0]["rule"]["verdict"]
            await asyncio.sleep(0.1)
            assert len(robot.sent) == 1
            sent_ev, _ = robot.sent[0]
            assert sent_ev["rule"]["id"] == rule["id"]
            evs = (await (await cl.get("/events?limit=5")).json())["events"]
            assert evs[0]["id"] == ev.id and evs[0]["rule"]["id"] == rule["id"] and evs[0]["snapshot"].startswith("/cameras/")
            assert (await (await cl.get(f"/events?since={ev.ts + 1}")).json())["events"] == []
            # second event within the cooldown: no Claude call, no dispatch
            n_calls = len(app.rules._client.calls)
            ev2 = Event("yard", "person", 0.9, [900, 400, 1000, 640], [950, 640], {"x": 3.1, "y": 1.0, "frame": "M", "map": None})
            app._on_event_thread(ev2, np.zeros((1080, 1920, 3), np.uint8))
            await asyncio.sleep(0.2)
            assert len(app.rules._client.calls) == n_calls and len(robot.sent) == 1
            assert (await cl.delete(f"/rules/{rule['id']}")).status == 200
            assert (await cl.delete(f"/rules/{rule['id']}")).status == 404
            assert (await cl.post("/rules", json={"text": ""})).status == 400
            await hub.close()
    asyncio.run(go())
