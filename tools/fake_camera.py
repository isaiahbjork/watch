"""A fake external camera for hub/cockpit/app work: synthetic yard frames + a camera_event every few seconds, served
the way Watch serves them, and registered with a hub YOU started (never the live hub).

    .venv/bin/python tools/fake_camera.py --hub http://127.0.0.1:8791 [--port 8795] [--every 3]

Events: a box around a sprite crossing the synthetic yard, ground point = its true position in M.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp
import cv2
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from watch.synth import Yard, look_at, paste_on_ground  # noqa: E402

CAT = cv2.imread(str(Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "chelsea.png"))


async def main(a):
    if ":8766" in a.hub:
        sys.exit("refusing: 8766 is the live hub")
    cam = look_at((2.0, -7.0, 3.5), (2.5, 0.0, 0.0), (1280, 720), 78.0)
    yard = Yard(cam, x0=-4, x1=10, y0=-4, y1=5)
    S = {"jpg": None, "seq": 0, "ev": None, "ws": set(), "snaps": {}}
    cond = asyncio.Condition()

    async def frames():
        n = 0
        while True:
            await asyncio.sleep(1 / 8)
            n += 1
            x, y = 0.5 + (n % 160) / 160 * 4.0, 0.6
            f = yard.frame()
            box = paste_on_ground(f, cam, CAT, x, y, 0.4)
            jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
            async with cond:
                S["jpg"], S["seq"], S["box"], S["xy"] = jpg, n, box, (x, y)
                cond.notify_all()

    async def events():
        i = 0
        while True:
            await asyncio.sleep(a.every)
            if S["jpg"] is None:
                continue
            i += 1
            x0, y0, x1, y1 = S["box"]
            eid = f"fake{i}"
            S["snaps"][eid] = S["jpg"]
            ev = {"t": "camera_event", "camera": "test-yard", "id": eid, "ts": time.time(), "label": "cat",
                  "description": "Cat crossing the yard (fake camera)",
                  "box": [round(x0 / 1280, 4), round(y0 / 720, 4), round((x1 - x0) / 1280, 4), round((y1 - y0) / 720, 4)],
                  "ground": {"x": round(S["xy"][0], 2), "y": round(S["xy"][1], 2), "frame": "M"},
                  "snapshot": f"/cameras/test-yard/events/{eid}.jpg", "source_snapshot": f"/snapshots/{eid}.jpg"}
            for ws in list(S["ws"]):
                try:
                    await ws.send_str(json.dumps(ev))
                except Exception:
                    S["ws"].discard(ws)

    async def mjpeg(req):
        r = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame"})
        await r.prepare(req)
        seq = -1
        try:
            while True:
                async with cond:
                    await cond.wait_for(lambda: S["jpg"] is not None and S["seq"] != seq)
                seq, j = S["seq"], S["jpg"]
                await r.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode()
                              + b"\r\n\r\n" + j + b"\r\n")
        except (ConnectionError, asyncio.CancelledError):
            pass
        return r

    async def evws(req):
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        S["ws"].add(ws)
        async for _ in ws:
            pass
        return ws

    async def snap(req):
        j = S["snaps"].get(req.match_info["id"])
        return web.Response(body=j, content_type="image/jpeg") if j else web.Response(status=404)

    app = web.Application()
    app.add_routes([web.get("/video.mjpeg", mjpeg), web.get("/hub/events", evws), web.get("/snapshots/{id}.jpg", snap)])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", a.port).start()
    tasks = [asyncio.create_task(frames()), asyncio.create_task(events())]
    info = {"id": "test-yard", "name": "Test yard", "kind": "other", "source_url": f"http://127.0.0.1:{a.port}/video.mjpeg",
            "w": 1280, "h": 720, "fps": 8, "calibrated": True, "events_url": f"ws://127.0.0.1:{a.port}/hub/events"}
    async with aiohttp.ClientSession() as s:
        while True:
            try:
                async with s.post(a.hub.rstrip("/") + "/cameras/register", json=info) as r:
                    print("register", r.status, flush=True)
            except Exception as e:
                print("register failed", type(e).__name__, flush=True)
            await asyncio.sleep(10)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True)
    ap.add_argument("--port", type=int, default=8795)
    ap.add_argument("--every", type=float, default=3.0)
    asyncio.run(main(ap.parse_args()))
