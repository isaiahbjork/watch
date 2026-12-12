import asyncio

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from watch.config import Config
from watch.events import Event, EventStore
from watch.pipeline import Pipeline, SharedDetector
from watch.server import App
from watch.sources import open_source


def make(tmp_path, cams):
    cfg = Config(tmp_path / "config.json", overrides={"detector": {"kind": "motion"}, "camera": {"warmup_s": 0},
                                                       "cameras": cams})
    shared = SharedDetector()

    def factory(view):
        return Pipeline(view, lambda: open_source(view["camera"]["source"], fps=8), detector=shared)
    return App(cfg, store=EventStore(tmp_path / "ev"), pipe_factory=factory), cfg


def test_two_cameras_add_remove_and_per_camera_events(tmp_path):
    async def go():
        app, cfg = make(tmp_path, [{"id": "side-yard", "name": "Side yard", "source": "synth:"},
                                   {"id": "front", "name": "Front door", "source": "synth:cat",
                                    "zones": [{"name": "porch", "kind": "include", "points": [[0, 0], [1, 0], [1, 1]]}]}])
        assert list(app.cams) == ["watch-side-yard", "watch-front"]
        assert app.cams["watch-front"].view.get("zones")[0]["name"] == "porch" and not app.cams["watch-side-yard"].view.get("zones")
        async with TestClient(TestServer(app.make_app())) as cl:
            infos = app.camera_infos()
            assert [i["id"] for i in infos] == ["watch-side-yard", "watch-front"]
            assert infos[1]["source_url"].endswith("/video.mjpeg?camera=watch-front")
            # per-camera feeds
            for cid in ("watch-side-yard", "watch-front"):
                r = await cl.get(f"/video.mjpeg?camera={cid}")
                assert (await r.content.readexactly(40)).startswith(b"--frame")
                r.close()
            # runtime add, persisted
            bad = await cl.post("/cameras/add", json={"name": "x", "source": "/etc/passwd"})
            assert bad.status == 400
            r = await (await cl.post("/cameras/add", json={"name": "Garage", "source": "synth:"})).json()
            assert r["camera"]["id"] == "watch-garage"
            r2 = await (await cl.post("/cameras/add", json={"name": "Garage", "source": "synth:cat"})).json()
            assert r2["camera"]["id"] == "watch-garage-2"  # same name: a new id
            assert (await cl.delete("/cameras/watch-garage-2")).status == 200
            assert [c["id"] for c in Config(tmp_path / "config.json").cameras()] == ["side-yard", "front", "garage"]
            lst = (await (await cl.get("/cameras")).json())["cameras"]
            assert [c["name"] for c in lst] == ["Side yard", "Front door", "Garage"]
            # zones are per camera
            await cl.post("/api/config?camera=watch-garage", json={"zones": [{"name": "z", "kind": "exclude", "points": [[0, 0], [0.1, 0], [0.1, 0.1]]}]})
            assert len(app.cams["watch-garage"].view.get("zones")) == 1 and len(app.cams["watch-front"].view.get("zones")) == 1
            # a hub socket per camera only gets that camera's events
            ws_front = await cl.ws_connect("/hub/events?camera=watch-front")
            ws_all = await cl.ws_connect("/hub/events")
            await asyncio.sleep(0.05)
            app._on_event_thread(Event("watch-side-yard", "cat", 0.9, [0, 0, 10, 10], [5, 10], None), np.zeros((8, 8, 3), np.uint8))
            app._on_event_thread(Event("watch-front", "cat", 0.9, [0, 0, 10, 10], [5, 10], None), np.zeros((8, 8, 3), np.uint8))
            got_all = [await ws_all.receive_json(timeout=3) for _ in range(2)]
            assert {m["camera"] for m in got_all} == {"watch-side-yard", "watch-front"}
            m = await ws_front.receive_json(timeout=3)
            assert m["camera"] == "watch-front" and m["snapshot"].startswith("/cameras/watch-front/events/")
            evs = (await (await cl.get("/events?camera=watch-front")).json())["events"]
            assert [e["camera"] for e in evs] == ["watch-front"]
            await ws_front.close()
            await ws_all.close()
            assert (await cl.delete("/cameras/watch-garage")).status == 200
            assert "watch-garage" not in app.cams and len(Config(tmp_path / "config.json").cameras()) == 2
    asyncio.run(go())


def test_old_single_camera_config_still_works(tmp_path):
    import json
    (tmp_path / "config.json").write_text(json.dumps({"camera": {"name": "Side yard", "source": "synth:"},
                                                       "zones": [{"name": "a", "kind": "exclude", "points": [[0, 0], [1, 0], [1, 1]]}]}))
    cfg = Config(tmp_path / "config.json", overrides={"detector": {"kind": "motion"}})
    cams = cfg.cameras()
    assert cams == [{"id": "side-yard", "name": "Side yard", "source": "synth:", "zones": cams[0]["zones"], "calibration": None}]
    assert cams[0]["zones"][0]["name"] == "a"
