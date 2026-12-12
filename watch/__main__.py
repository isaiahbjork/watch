"""python -m watch [--source SPEC] [--data DIR] [--port N] [--hub-state WS] [--hub-dispatch WS] ...

Examples:
    python -m watch --source "avf:Razer Kiyo"                       # USB webcam by name, UI on 127.0.0.1:8790
    python -m watch --source rtsp://user:pass@cam/stream1 --fps 3    # RTSP camera (keep credentials out of git)
    python -m watch --source synth: --detector motion               # no camera: synthetic yard
    python -m watch --hub-state ws://127.0.0.1:8766/ws              # read the dog's pose from a Heel hub (viewer)
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from aiohttp import web

from .config import Config
from .events import EventStore
from .pipeline import Pipeline, SharedDetector
from .robots import make_robot
from .server import App
from .sources import avf_devices, open_source


def main(argv=None):
    p = argparse.ArgumentParser(prog="watch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data", help="config, events, snapshots (default ./data)")
    p.add_argument("--source", help='"avf:<device name>", rtsp://..., http(s)://..., a file, a folder, "synth:"')
    p.add_argument("--fps", type=float)
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--detector", choices=("dfine", "motion"))
    p.add_argument("--hub", help="Heel hub base URL, e.g. http://127.0.0.1:8766: pose feed (viewer) + register this "
                   "camera so the hub's cockpit/app show it. Dispatch stays off unless --hub-dispatch is given.")
    p.add_argument("--hub-state", help="Heel hub WS for the robot pose (read-only), e.g. ws://127.0.0.1:8766/ws")
    p.add_argument("--hub-dispatch", help="Heel hub WS for tasks (role watch); omit = dispatch off")
    p.add_argument("--hub-role", choices=("watch", "pilot"))
    p.add_argument("--hub-code-file", help="file with the hub pairing code")
    p.add_argument("--hub-register", action="store_true",
                   help="register this camera with the hub (POST /cameras/register) so Heel's app shows it")
    p.add_argument("--vision", choices=("on", "off"), help="Claude check on events (sends snapshots to the API)")
    p.add_argument("--no-robot", action="store_true")
    p.add_argument("--list-devices", action="store_true", help="list AVFoundation cameras and exit")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.list_devices:
        print("\n".join(avf_devices()))
        return
    o: dict = {"camera": {}, "server": {}, "detector": {}, "robot": {}, "vision": {}}
    if a.source:
        o["camera"]["source"] = a.source
    if a.fps:
        o["camera"]["fps"] = a.fps
    if a.host:
        o["server"]["host"] = a.host
    if a.port:
        o["server"]["port"] = a.port
    if a.detector:
        o["detector"]["kind"] = a.detector
    if a.hub:
        base = a.hub.rstrip("/")
        o["robot"]["state_url"] = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws"
        o["robot"]["register_camera"] = True
    if a.hub_state is not None:
        o["robot"]["state_url"] = a.hub_state
    if a.hub_dispatch is not None:
        o["robot"]["dispatch_url"] = a.hub_dispatch
    if a.hub_role:
        o["robot"]["role"] = a.hub_role
    if a.hub_code_file:
        o["robot"]["code_file"] = a.hub_code_file
    if a.hub_register:
        o["robot"]["register_camera"] = True
    if a.vision:
        o["vision"]["enabled"] = a.vision == "on"
    data = Path(a.data)
    cfg = Config(data / "config.json", overrides=o)
    cam = cfg["camera"]
    store = EventStore(data / "events", retention_days=float(cfg["events"]["retention_days"]))
    robot = None if a.no_robot else make_robot(cfg["robot"]) if (cfg["robot"].get("state_url") or
                                                                cfg["robot"].get("dispatch_url")) else None
    cams = cfg.cameras()  # v0.1 configs (one `camera`) read as a list of one
    if a.source:  # --source replaces the first camera's source (one-camera use)
        cfg.update_camera(cams[0]["id"], {"source": a.source})
    shared = SharedDetector()  # one model for all cameras, loaded on the first motion anywhere

    def pipe_factory(view):
        def src():
            c = view["camera"]
            return open_source(c["source"], fps=c["fps"], size=tuple(c["size"]), loop=True)
        return Pipeline(view, src, robot=robot, detector=shared)

    app = App(cfg, store=store, robot=robot, pipe_factory=pipe_factory)
    srv = cfg["server"]
    print(f"Watch UI: http://{srv['host']}:{srv['port']}/  (cameras: "
          f"{', '.join(c['name'] + ' = ' + str(c['source']) for c in cfg.cameras())})", flush=True)
    web.run_app(app.make_app(), host=srv["host"], port=int(srv["port"]), print=None)


if __name__ == "__main__":
    main()
