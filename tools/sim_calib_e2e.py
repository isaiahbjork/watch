"""Automatic calibration end to end against a SIM hub you started (never the live hub):

    .venv/bin/python tools/sim_calib_e2e.py --hub ws://127.0.0.1:8791/ws [--latency 0.15] [--seconds 60]

1. Watch's Heel adapter reads the sim dog's pose from the hub (viewer, exactly as with the real dog).
2. A pilot connection walks the SIM dog around (sim only; the script refuses port 8766).
3. A synthetic camera renders the tag on the dog's back at the pose the dog had `latency` s before each frame
   arrives (camera delay), the pipeline's TagCollector detects the tag and collects sightings.
4. Solve (latency scanned 0-0.5 s) and compare ground points against the true synthetic camera.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from watch.geometry import Pose4, TagMount  # noqa: E402
from watch.pipeline import TagCollector  # noqa: E402
from watch.robots.heel import HeelAdapter  # noqa: E402
from watch.synth import Yard, draw_robot, look_at  # noqa: E402

# (vx, wz, seconds): out along the lot, turn, back on another line, with stops
PLAN = [(0.0, 0.0, 1.0), (0.4, 0.0, 6.0), (0.0, 0.0, 1.5), (0.0, 0.8, 2.0), (0.0, 0.0, 1.0), (0.4, 0.0, 3.0),
        (0.0, 0.0, 1.5), (0.0, 0.8, 2.0), (0.0, 0.0, 1.0), (0.4, 0.0, 5.0), (0.0, 0.0, 1.5), (0.0, -0.8, 2.5),
        (0.0, 0.0, 1.0), (0.4, 0.0, 3.0), (0.0, 0.0, 1.5), (0.0, 0.8, 2.0), (0.4, 0.0, 4.0), (0.0, 0.0, 2.0)]


async def pilot_walk(url, stop):
    async with aiohttp.ClientSession() as s, s.ws_connect(url) as ws:
        await ws.send_str(json.dumps({"t": "hello", "role": "pilot", "name": "sim-walker"}))
        await ws.send_str(json.dumps({"t": "take_control"}))
        for vx, wz, dur in PLAN:
            end = time.monotonic() + dur
            while time.monotonic() < end and not stop.is_set():
                await ws.send_str(json.dumps({"t": "move", "vx": vx, "vy": 0.0, "wz": wz}))
                await asyncio.sleep(0.1)
        await ws.send_str(json.dumps({"t": "move", "vx": 0, "vy": 0, "wz": 0}))
        await ws.send_str(json.dumps({"t": "release_control"}))


async def main(a):
    if ":8766" in a.hub:
        sys.exit("refusing: 8766 is the live hub")
    robot = HeelAdapter(state_url=a.hub)
    await robot.start()
    while robot.poses.latest() is None:
        await asyncio.sleep(0.1)
    cam = look_at((2.0, -7.0, 3.5), (2.5, 0.0, 0.0), (1920, 1080), 78.0)
    yard = Yard(cam, x0=-4, x1=10, y0=-4, y1=5)
    mount = TagMount(size=a.tag)
    tc = TagCollector({"id": 0, "size_m": a.tag, "dz": mount.dz, "max_speed": 0.6, "max_yaw_rate": 0.9})
    tc.start()
    stop = asyncio.Event()
    walker = asyncio.create_task(pilot_walk(a.hub, stop))
    t_end = time.monotonic() + a.seconds
    frames = 0
    while time.monotonic() < t_end and not walker.done():
        await asyncio.sleep(1.0 / a.fps)
        t_frame = time.monotonic()
        p = robot.poses.at(t_frame - a.latency) or robot.poses.latest()
        if p is None:
            continue
        img = yard.frame()
        px = draw_robot(img, cam, Pose4(p.x, p.y, p.z, p.yaw), mount)
        # the live pipeline hands motion regions; here: a box around the robot
        lo, hi = px.min(axis=0), px.max(axis=0)
        region = (int(lo[0]) - 40, int(lo[1]) - 40, int(hi[0]) + 40, int(hi[1]) + 40)
        await asyncio.get_running_loop().run_in_executor(None, tc.on_frame, t_frame, img, [region])
        frames += 1
    stop.set()
    await walker
    tc.stop()
    xs = [robot.poses.at(t) for t, _ in tc.raw]
    print(f"frames {frames}, tag sightings {len(tc.raw)}")
    cal = tc.solve(robot.poses, cam.image_size, f_known=cam.f if a.f_known else None)
    errs = []
    for gx in np.linspace(-1, 6, 15):
        for gy in np.linspace(-2.2, 2.2, 9):
            uv = cam.ground_to_pixel(gx, gy)
            if uv is None or not (0 <= uv[0] < 1920 and 0 <= uv[1] < 1080):
                continue
            q = cal.pixel_to_ground(*uv)
            errs.append(math.hypot(q[0] - gx, q[1] - gy))
    e = np.array(errs)
    out = {"sightings": len(tc.raw), "used": cal.n, "latency_true": a.latency, "latency_fit": cal.extra["latency_s"],
           "rejected": cal.extra.get("rejected"), "coverage_m2": cal.extra["coverage_m2"],
           "f_true": round(cam.f, 1), "f_est": round(cal.f, 1), "f_known": a.f_known,
           "cam_err_m": round(float(np.linalg.norm(cal.center - cam.center)), 3), "residual_px": cal.residual_px,
           "residual_m": cal.residual_m, "ground_rms_m": round(float(np.sqrt(np.mean(e ** 2))), 3),
           "ground_max_m": round(float(e.max()), 3), "frame": cal.frame}
    print(json.dumps(out))
    await robot.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True)
    ap.add_argument("--latency", type=float, default=0.15)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fps", type=float, default=4)
    ap.add_argument("--tag", type=float, default=0.12)
    ap.add_argument("--f-known", action="store_true")
    asyncio.run(main(ap.parse_args()))
