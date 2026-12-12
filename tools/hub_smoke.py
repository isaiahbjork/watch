"""End-to-end dispatch check against a Heel hub YOU started in sim/replay mode (never the live hub).

    .venv/bin/python tools/hub_smoke.py --hub ws://127.0.0.1:8791/ws [--x 2 --y 1] [--timeout 90]

Connects the Heel adapter (pose feed as viewer + dispatch as role "watch"), waits for poses, raises a synthetic
event at (x, y) in the map frame, dispatches it, and prints the agent's events until the task ends. Refuses port
8766 (the live hub on this Mac).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from watch.events import Event  # noqa: E402
from watch.robots.heel import HeelAdapter  # noqa: E402


async def main(a):
    if ":8766" in a.hub:
        sys.exit("refusing: 8766 is the live hub; start a sim hub on another port")
    r = HeelAdapter(state_url=a.hub, dispatch_url=a.hub, role=a.role)
    await r.start()
    t0 = time.monotonic()
    while r.poses.latest() is None and time.monotonic() - t0 < 10:
        await asyncio.sleep(0.1)
    p = r.poses.latest()
    print("pose", None if p is None else (round(p.x, 2), round(p.y, 2), round(p.yaw, 2), p.frame), "map", r.map_name,
          "T_M_odom", r.T_M_odom)
    ev = Event(camera="yard", label="cat", confidence=0.91, box=[900, 500, 1000, 600], foot=[950, 600],
               ground={"x": a.x, "y": a.y, "frame": "M" if r.T_M_odom else "odom", "map": r.map_name},
               description="cat crossing the lawn (smoke test)").to_dict()
    done = asyncio.Event()
    log = []

    def on_update(d):
        last = d["log"][-1] if d.get("log") else {}
        log.append(last)
        print(f"  [{time.monotonic() - t0:5.1f}s] {d['status']:9s} {last.get('kind')}: {str(last.get('text'))[:110]}")
        if d["status"] in ("done", "failed", "cancelled"):
            done.set()

    t0 = time.monotonic()
    res = await r.dispatch(ev, on_update, accuracy_m=0.3)
    print("dispatch:", json.dumps({k: v for k, v in res.items() if k != "log"})[:600])
    if res["status"] != "failed":
        try:
            await asyncio.wait_for(done.wait(), a.timeout)
        except asyncio.TimeoutError:
            print("timeout waiting for the task to end")
    print("role acked:", r.ack and r.ack.get("role"), "| events:", len(log), "| final:", log[-1].get("kind") if log else None)
    await r.stop()
    return 0 if log and log[-1].get("kind") == "done" else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True)
    ap.add_argument("--x", type=float, default=2.0)
    ap.add_argument("--y", type=float, default=1.0)
    ap.add_argument("--role", default="watch")
    ap.add_argument("--timeout", type=float, default=90)
    sys.exit(asyncio.run(main(ap.parse_args())))
