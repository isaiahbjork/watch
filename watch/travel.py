"""Direction of travel of one tracked detection (go2live 12-13): where it came into the view, which way it is
heading in the image, how fast, and (calibrated cameras) its ground velocity.

`motion_of(path, size, ground_of)` takes a Track.path [(t, cx, cy, foot_u, foot_v), ...] (oldest first) and returns
None (too short) or
  {entered_from: "left"|"right"|"top"|"bottom"|"mid-frame", heading_to: edge|"standing", vx_px_s, vy_px_s,
   speed_px_s, span_s, ground_v?: {vx, vy, speed_m_s, frame}}
Velocity = the box centre over the last `window_s` (end points, robust enough at 2-5 detector Hz). Ground velocity =
the foot point through the calibration at the same two times (only for things standing on the ground).
`describe(m)` -> one short line for event descriptions and agent updates.
"""
from __future__ import annotations

import math

EDGE_FRAC = 0.12  # a first box this close to an edge (fraction of the frame side) = it walked in from there
STILL_FRAC = 0.03  # slower than this fraction of the frame width per second = standing


def _edge_near(cx, cy, W, H, frac=EDGE_FRAC):
    d = {"left": cx / W, "right": (W - cx) / W, "top": cy / H, "bottom": (H - cy) / H}
    e = min(d, key=d.get)
    return e if d[e] <= frac else None


def _edge_toward(cx, cy, vx, vy, W, H):
    """The frame edge a ray from (cx, cy) along (vx, vy) hits first."""
    best, tmin = None, math.inf
    for e, t in (("left", -cx / vx if vx < 0 else math.inf), ("right", (W - cx) / vx if vx > 0 else math.inf),
                 ("top", -cy / vy if vy < 0 else math.inf), ("bottom", (H - cy) / vy if vy > 0 else math.inf)):
        if 0 <= t < tmin:
            best, tmin = e, t
    return best


def motion_of(path, size, ground_of=None, window_s: float = 2.0) -> dict | None:
    if not path or len(path) < 2:
        return None
    W, H = size
    t1, cx1, cy1, fu1, fv1 = path[-1]
    p0 = next((p for p in path if t1 - p[0] <= window_s), path[0])
    if p0 is path[-1]:
        p0 = path[-2]
    t0, cx0, cy0, fu0, fv0 = p0
    dt = t1 - t0
    if dt <= 0.05:
        return None
    vx, vy = (cx1 - cx0) / dt, (cy1 - cy0) / dt
    speed = math.hypot(vx, vy)
    first = path[0]
    out = {"entered_from": _edge_near(first[1], first[2], W, H) or "mid-frame",
           "heading_to": "standing" if speed < STILL_FRAC * W else _edge_toward(cx1, cy1, vx, vy, W, H),
           "vx_px_s": round(vx, 1), "vy_px_s": round(vy, 1), "speed_px_s": round(speed, 1),
           "span_s": round(t1 - first[0], 1)}
    if ground_of is not None:
        g0, g1 = ground_of(fu0, fv0), ground_of(fu1, fv1)
        if g0 and g1 and g0.get("frame") == g1.get("frame"):
            gvx, gvy = (g1["x"] - g0["x"]) / dt, (g1["y"] - g0["y"]) / dt
            out["ground_v"] = {"vx": round(gvx, 2), "vy": round(gvy, 2), "speed_m_s": round(math.hypot(gvx, gvy), 2),
                               "frame": g1.get("frame")}
    return out


def describe(m: dict | None) -> str:
    if not m:
        return ""
    s = f"entered from the {m['entered_from']} edge" if m["entered_from"] != "mid-frame" else "appeared mid-frame"
    if m["heading_to"] == "standing":
        s += ", standing still"
    else:
        s += f", heading toward the {m['heading_to']} edge at {m['speed_px_s']:.0f} px/s"
    g = m.get("ground_v")
    if g and g["speed_m_s"] >= 0.1:
        s += f" (ground {g['speed_m_s']:.1f} m/s, heading {math.degrees(math.atan2(g['vy'], g['vx'])):.0f} deg in " \
             f"{g['frame']})"
    return s
