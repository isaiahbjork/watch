# Heel hub: what Watch needs

Watch talks to Heel's hub (`go2hub`) over its WebSocket and HTTP API only.

## Already in the hub (no change)

- Pose feed: `hello role:"viewer" lite:true`, then `state` messages at 10 Hz: `pose {x, y, z, yaw}` (odom),
  `vel {vx, vy, wz}`, `body_height`, `map {name, T_M_odom {x, y, z, yaw}}`. Watch maps poses to the map frame
  (`M = Rz(yaw) * odom + t`) and takes ground z = `pose.z - body_height`.
- `GET /map/cloud`: the map points, for the click-on-the-map calibration page (read-only).
- The agent: `agent_task {text, id, chat}` -> Claude plans, DimOS walks; progress as `agent_event`.

## The change: role "watch" (proposal, branch `ws/watch-hub`)

Today only a paired pilot may send `agent_task`, and a pilot can also drive. A camera should be able to ask for a
look and nothing else. The patch (go2hub `safety.py`, `agenthook.py`, test `tests/test_watch_role.py`):

- `hello role:"watch"` is paired like a pilot (needs the pairing code when the hub requires one; otherwise it is a
  viewer).
- A `"watch"` client may send only `hello`, `ping`, `agent_task`, `agent_cancel`, `agent_chats`, `agent_chat_get`.
  Everything else is dropped in `AgentHook.handle` before any other handler: no move, goal, take_control, action,
  stop/estop, settings, map or memory writes.
- A camera task while any task is armed is refused (`agent_event kind:"failed"` "busy with another task"): a camera
  never queues into or interrupts a person's task.
- `agent_cancel` from a camera cancels only the task that camera started.

Unpatched hub: run Watch with `--hub-role pilot` (and the pairing code). That works, but the camera then holds a
pilot role, so prefer the patch.

## External cameras contract (hub brief v1)

So the app and cockpit can show the camera next to the dog's: with `--hub-register` Watch POSTs
`/cameras/register {id, name, kind, source_url, w, h, fps, calibrated, events_url}` to the hub every 30 s
(`source_url` = Watch's `/video.mjpeg`, redacted, no boxes; `events_url` = Watch's `/hub/events` WebSocket, which
sends `camera_event` messages with `box` as `[x, y, w, h]` fractions of the frame and `snapshot` as the hub path
`/cameras/{id}/events/{event_id}.jpg`; the hub proxies that to Watch's `/snapshots/{event_id}.jpg`, given as
`source_snapshot`). Hub side of that contract: not in the `ws/watch-hub` branch.
