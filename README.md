# Watch

Watch turns a fixed camera into an agentic security camera for robots. It sees something, works out where that thing
stands on the ground in the robot's map, and sends a robot to go and look.

- Any fixed camera: a USB webcam today (by device name), an RTSP or HTTP MJPEG security camera, a video file or an
  image folder.
- Generic: camera -> ground-point events -> any robot. The first robot is a Unitree Go2 running
  [Heel](https://github.com/isaiahbjork/heel) (app + hub; DimOS plans the walking).
- Local first: frames never leave the machine unless you turn on the optional Claude check. Nothing is recorded.

Status: v0.1, works end to end on synthetic scenes and against a simulated Heel hub. Not yet tested with the real
dog walking through a real camera's view (see [Limits](#limits-and-unverified)).

## How it works

```
 camera ──> source ──> motion gate ──> detector ──> tracker ──> event ──────────────> UI / JSON / WebSocket
 (USB, RTSP,  (ffmpeg,   (MOG2 on a     (D-FINE-N on    (IoU +       │ {time, camera, label,
  MJPEG, file) <=5 fps,   480 px copy,   moving regions  foot-point  │  description, box, ground xy,
               latest     zones masked)  only, <=2 Hz,   distance)   │  confidence, snapshot}
               frame only)               1 thread)                   │
                                                                     ├── ground point: bottom-centre of the box
                                                                     │   -> calibration -> (x, y) in the map frame
                                                                     ├── optional Claude check (claude-opus-5-5):
                                                                     │   "worth sending the robot?" + one-line
                                                                     │   description; rate-limited, cached
                                                                     └── dispatch (manual button, or auto for
                                                                         armed labels) ──> robot adapter
                                                                                              │
     calibration ◄── robot pose feed (read-only) ◄──────────────────────────────────────── Heel hub (WS)
     (AprilTag on the robot, or                                                               │ agent_task
      4+ clicked floor points)                                                                ▼
                                                                                   Heel's Claude agent plans
                                                                                   the trip, DimOS walks it
```

Code map:

| file | what |
|---|---|
| `watch/sources.py` | AVFoundation by name, RTSP/HTTP via ffmpeg (newest frame only), file, folder, synthetic |
| `watch/motion.py` | MOG2 motion gate, region merge, detector crops |
| `watch/detector.py` | D-FINE-N COCO on onnxruntime CPU, weights fetched once (pinned sha256) |
| `watch/tracker.py` | IoU tracker: one object crossing the view = one event |
| `watch/geometry.py` | homography (manual) and pinhole (tag) calibration, pixel -> ground |
| `watch/tags.py` | tag36h11 detection (OpenCV aruco) |
| `watch/pipeline.py` | the camera loop, CPU budget, tag sighting collector, robot self-filter |
| `watch/events.py` | event store: JSONL index + snapshots, retention |
| `watch/vision.py` | optional Claude check |
| `watch/robots/` | robot adapter interface + Heel adapter |
| `watch/server.py`, `watch/web/` | local UI + API |
| `watch/synth.py` | procedural yard, camera, tagged robot, for tests and demos |

## Setup

Needs Python 3.10+ and ffmpeg on the PATH (`brew install ffmpeg`).

```sh
git clone <this repo> watch && cd watch
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/python -m watch --list-devices                  # macOS camera names
.venv/bin/python -m watch --source "avf:Razer Kiyo"        # UI on http://127.0.0.1:8790/
```

The detector weights (15 MB) download on the first motion into `~/.cache/watch/models` (or `$WATCH_MODEL_DIR`).

Other sources:

```sh
.venv/bin/python -m watch --source rtsp://user:pass@192.168.1.20/stream1 --fps 3   # keep credentials out of git
.venv/bin/python -m watch --source http://cam.local/video.mjpg
.venv/bin/python -m watch --source clip.mp4          # or a folder of images
.venv/bin/python -m watch --source synth: --detector motion   # no camera at all
```

A USB camera is opened in a mode it supports (default 1920x1080@30; the Razer Kiyo has only that one); ffmpeg drops
to `camera.fps` (default 30, the camera's max: the live feed rate, no cap; `camera.stream_width` defaults to the full source width) and the detection pipeline looks at `camera.detect_fps` of those
(default 4). A missing or busy camera is retried every 2-30 s; Watch keeps running. Settings live in `data/config.json` (written by the UI); flags override
it for the run.

### With Heel (Unitree Go2)

Heel's hub starts Watch itself when Watch is installed at `~/watch` (or `GO2HUB_WATCH_DIR`) with its `.venv`:
nothing else to run. The hub then lists the camera (`GET /cameras`, `state.cameras`), proxies its live feed to the
cockpit and the iPhone app (`/cameras/<id>/video.mjpeg`, downscaled and rate-capped per client), relays its events
(`camera_event`) and pins them on the LiDAR map. Watch listens on loopback only (hub port + 24, e.g. 8790). First
install of the side-yard camera: [docs/side-yard.md](docs/side-yard.md).

By hand:

```sh
.venv/bin/python -m watch --hub http://127.0.0.1:8766     # pose feed + register the camera with the hub
# pose only (read-only viewer): calibration + "don't alert on the dog itself"
.venv/bin/python -m watch --hub-state ws://127.0.0.1:8766/ws
# plus dispatch (the hub needs the role "watch" change, see docs/heel-hub.md)
.venv/bin/python -m watch --hub-state ws://127.0.0.1:8766/ws --hub-dispatch ws://127.0.0.1:8766/ws \
    --hub-code-file ~/.go2hub_code
# plus show this camera in Heel's app/cockpit (hub "External cameras" contract)
.venv/bin/python -m watch ... --hub-register
```

## Calibration

Events carry a ground point only after calibration. Both methods give `(x, y)` in the hub's map frame `M` (the
persisted map; falls back to `odom` when the hub has no map transform).

**Automatic (robot walk-through).** The Go2 wears an AprilTag (tag36h11 id 0, 120 mm black square, flat on its
back, printed top edge toward the head; print file in Heel's `go2scan/tag`). In the UI: Calibrate, Start
collecting, walk the dog slowly around the part of the yard you care about (cover an area, not a line; stop now and
then), Solve, Apply. Watch pairs every tag sighting with the dog's pose from the hub, then solves the camera's pose
and focal length (pinhole, principal point at the centre, no lens distortion) with OpenCV's PnP over a focal-length
search. It also fits the camera-to-hub delay (0 to 0.5 s) and tries all four corner orders, so a tag mounted turned
by 90 degrees still works. It reports the residual in pixels and in metres.

**Manual.** Click 4 or more floor points in the camera frame and type their map coordinates, or load the hub's map
in the same page and click the matching spot. With 5 or more points the residual is a leave-one-out error.

Measured on synthetic scenes (`tools/eval_calib.py`, camera 3.2 m up, HFOV 78 deg, yard 2-11 m away, 160 frames):

| case | sightings used | ground error RMS (<= 9 m) | p95 | camera position error |
|---|---|---|---|---|
| 120 mm tag, perfect poses | 43 | 0.003 m | 0.004 m | 0.003 m |
| 120 mm tag, 3 cm / 0.03 rad pose noise | 41 | 0.042 m | 0.089 m | 0.20 m |
| same, focal length known (`camera.hfov_deg`) | 42 | 0.011 m | 0.019 m | 0.03 m |
| 180 mm tag, 3 cm / 0.03 rad pose noise | 104 | 0.007 m | 0.012 m | 0.02 m |
| 120 mm tag, 8 cm / 0.08 rad pose noise | 41 | 0.105 m | 0.218 m | 0.59 m |

Against a simulated Heel hub (`tools/sim_calib_e2e.py`: the hub's sim dog walked by a pilot connection, the tag
rendered at the pose the dog had 0.15-0.25 s before each frame): the delay was recovered exactly (0.15 and 0.25 s),
ground error RMS 0.011-0.013 m.

What the numbers say: the solve is right; what limits it is (1) the tag's size in the image and (2) how noisy the
dog's pose is. A flat 120 mm tag seen from a low window at a grazing angle is only readable to about 7 m (synthetic,
with Watch's 2x upscaled crop around motion); 180 mm doubled the usable sightings. If you know the camera's
horizontal field of view, set `camera.hfov_deg`: it removes the focal length from the solve and cuts the error 3-4x.

Event positions (detector on a real photo pasted at known ground points, true calibration): 0.009-0.018 m error at
3-10 m. Not detected at 11.7 m (a 0.35 m tall object is ~25 px there).

**Limitation that never goes away:** the ground point is the bottom-centre of the detection box. It is only right for
things standing on the ground and fully in view. A person half hidden behind a fence, a bird on the fence or anything
on a table maps to the wrong place (usually farther away). The robot's agent is told the position accuracy and that
it only holds for things on the ground.

## Events and API

UI at `http://127.0.0.1:8790/` (binds loopback by default): live view with boxes, events (snapshot, label, Claude's
line, ground point, robot status, Send robot / Cancel), calibration, zones, settings.

```
GET  /api/status                     pipeline fps/CPU, calibration, robot, Claude check
GET  /api/events?limit=100           newest first;  GET /api/events/{id}
POST /api/events/{id}/dispatch       send the robot;  POST /api/events/{id}/cancel
GET  /snapshots/{id}.jpg
GET|POST /api/config                 zones, dispatch, vision, detector, tag, events (not robot URLs or the source)
GET|DELETE /api/calibration;  POST /api/calibration/manual {points:[[u,v,x,y],...]};  POST /api/calibration/tag {action}
POST /api/ground {u, v}              pixel -> ground point
WS   /ws                             {"t":"event"|"event_update"|"status", ...}
GET  /video.mjpeg                    redacted frames, no boxes (what a robot hub shows its users)
WS   /hub/events                     events in the hub's camera_event shape (box as [x, y, w, h] of the frame)
```

Event:

```json
{"id": "20261212-121530-3fa9c1", "time": "2026-12-12T19:15:30+00:00", "ts": 1797102930.1, "camera": "yard",
 "label": "cat", "description": "cat crossing the lawn near the path", "confidence": 0.91,
 "box": [912.0, 488.5, 1004.2, 601.0], "foot": [958.1, 601.0],
 "ground": {"x": 5.42, "y": 2.03, "frame": "M", "map": "backyard"}, "track": 7,
 "snapshot": "/snapshots/20261212-121530-3fa9c1.jpg",
 "vision": {"worth_sending": true, "description": "...", "source": "claude"},
 "dispatch": {"status": "working", "task_id": "w-20261212-121530-3fa9c1", "log": [...]}}
```

## Robot dispatch

Modes (Settings): `off`, `manual` (default: a Send robot button on each event), `auto` (events with an armed label go
out on their own; with the Claude check on, only when Claude says it is worth it; one dispatch per cooldown).

Heel adapter: Watch connects to the hub as role `"watch"` and sends one `agent_task`:

> Watch camera 'yard' saw cat crossing the lawn (cat, confidence 0.91) 3 s ago at about (5.4, 2.0) in your odom
> frame (map 'backyard': (5.4, 2.0)). Position accuracy is about +/-0.3 m and only holds for things standing on the
> ground. Go and look there, then report what you see. Follow your normal safety rules; if it is a person, stop at a
> polite distance (2 m or more) and only look.

Heel's Claude agent plans the trip under its own rules (Plan only mode = no motion; any stick touch, Stop or Kill
cancels) and Watch follows the task's `agent_event`s into the event's dispatch log. Watch never sends move, goal,
action or control messages, and the hub drops them from a `"watch"` client anyway. A camera task never interrupts or
queues into a task a person started. Hub side: [docs/heel-hub.md](docs/heel-hub.md).

Other robots: implement `watch/robots/base.py` (`dispatch(event)`, optional pose feed) and add it to
`watch/robots/__init__.py`.

## Privacy

- Frames stay on the machine. Live frames are never written to disk (no recording, no option for it in v0.1).
- Only event snapshots are stored (`data/events/snap/`), deleted after `events.retention_days` (default 7).
- Zones: exclude polygons (a neighbour's yard, the street) are masked before motion detection, detections whose foot
  point falls in them are dropped, and they are blacked out in every stored snapshot, in `/video.mjpeg` and in
  `/frame.jpg`. Include polygons restrict attention without blacking anything out.
- The Claude check is off by default. When on, the event snapshot (exclude zones already black) and a crop go to the
  Anthropic API; the prompt asks for what and where, never who. The key is read from `~/.anthropic_api_key` at call
  time and never logged.
- The UI and API bind 127.0.0.1. Put them behind your own auth before exposing them.

## Performance

Measured on an M-series MacBook Pro with a Razer Kiyo at 1920x1080 (earlier defaults: ffmpeg dropped 30 -> 8 fps; detection looks at
4 of them):

| | Watch process | ffmpeg |
|---|---|---|
| no stream pulled, no motion (detection only, 4 fps) | ~3 % of one core | ~7 % |
| no stream pulled, continuous motion | 20-25 % | ~8 % |
| hub pulling the 1280 px live feed at 8 fps, no motion | ~22 % | ~6 % |
| hub pulling the full 1920 px feed at 30 fps (today's default) | not measured here; the coordinator saw 31 fps through the hub | |

The live feed costs a resize + JPEG encode per frame; it is only encoded while someone pulls `/video.mjpeg`.

D-FINE-N takes ~77 ms per crop with 2 threads, ~122 ms with 1. The CPU budget: the motion gate runs every frame; the
detector runs at most 2 times a second (`detector.max_hz`), on one crop (`detector.max_crops`), one thread, and skips
a slot when it overran the last one. Before that budget, constant motion cost 60-130 % CPU.

Claude check: one call ~3.5 s, ~1.8k input + ~50 output tokens (two images). Default limits: one call per 20 s, 30
per hour, similar events within 10 minutes reuse the cached answer.

## Tests

```sh
.venv/bin/python -m pytest -q             # 28 tests, ~15 s; the detector tests download the weights once
.venv/bin/python tools/eval_calib.py      # synthetic calibration benchmark (JSON line)
# against a Heel hub YOU started in sim mode on a free port (never a live hub):
.venv/bin/python tools/hub_smoke.py --hub ws://127.0.0.1:8791/ws
.venv/bin/python tools/sim_calib_e2e.py --hub ws://127.0.0.1:8791/ws --tag 0.18
.venv/bin/python tools/fake_camera.py --hub http://127.0.0.1:8791        # a synthetic camera + events for UI work
.venv/bin/python tools/shot.py "http://127.0.0.1:8791/?cam=test-yard" out.png --dark   # live-page screenshot
```

All test imagery is generated, except one CC0 cat photo (`tests/fixtures/README.md`). No people.

## Limits and UNVERIFIED

- Ground points only for things standing on the ground (see Calibration).
- The robot is recognised by its tag inside a detection box (works before calibration) or, once calibrated, by its
  pose; an untagged robot of another kind would raise events on itself.
- Not yet run with the real dog walking through the camera's view (the dog was in view and its tag was read through
  the window screen, but no calibration walk yet): the tag detection range outdoors, the real camera-to-hub
  delay, the pose noise of the Go2's odometry and the map transform are UNVERIFIED. Expect the real error to sit
  between the "3 cm" and "8 cm" rows above until measured.
- Tag mount height on the dog (`tag.dz`, default 0.09 m above the hub's body pose) is UNVERIFIED: measure it.
- Lens distortion is not modelled. Fine for the Kiyo-class webcam in the middle of the frame; a wide-angle security
  camera needs an intrinsic calibration first (not in v0.1).
- Through a window: the Kiyo's ring light reflects in the glass as a bright ring (seen on the first live test). Turn
  the light off, and put the lens against the glass or use a hood.
- Night: no IR handling; MOG2 and D-FINE degrade in the dark.
- COCO labels only. "Package" is not a COCO class (backpack/suitcase/handbag are the closest).
- One camera per process (run one Watch per camera, each on its own port).
- RTSP sources are implemented through ffmpeg and tested only with HTTP MJPEG and files here (no RTSP camera on the
  bench).

## Credits

- [Heel](https://github.com/isaiahbjork/heel) by Isaiah Bjorklund: the Go2 app + hub Watch dispatches to; its
  navigation runs on [DimOS](https://github.com/dimensionalOS/dimos) (Dimensional Inc., Apache-2.0).
- [D-FINE](https://github.com/Peterande/D-FINE) (Peng et al. 2024, Apache-2.0) for detection.
- OpenCV (MOG2, aruco/AprilTag tag36h11, PnP), onnxruntime, aiohttp, the Anthropic Python SDK.
- See [NOTICE](NOTICE).

## License

Apache-2.0. Copyright 2026 Isaiah Bjorklund.
