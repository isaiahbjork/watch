"""Robot adapter interface. Watch knows nothing about a specific robot beyond this.

A robot adapter gives Watch two things:
  * a pose feed (optional, read-only): the robot's body pose in the map frame over time, for automatic
    calibration and for not raising events on the robot itself;
  * dispatch: "go and check this ground point", returning a status that updates as the robot works.
"""
from __future__ import annotations

import bisect
import math
import threading
import time
from dataclasses import dataclass


@dataclass
class RobotPose:
    t: float  # local monotonic time the pose was received
    x: float  # body pose in the map frame M
    y: float
    z: float
    yaw: float
    ground_z: float  # ground height under the robot, M
    speed: float  # |v| m/s
    yaw_rate: float  # rad/s
    frame: str = "M"  # "M" when the hub reported T_M_odom, else "odom"
    map_name: str | None = None
    odom: tuple | None = None  # (x, y, z, yaw) in odom


class PoseBuffer:
    """Thread-safe, time-ordered robot poses; interpolation at an arbitrary time."""

    def __init__(self, keep_s: float = 30.0):
        self.keep_s = keep_s
        self._t: list[float] = []
        self._p: list[RobotPose] = []
        self._lock = threading.Lock()

    def add(self, p: RobotPose) -> None:
        with self._lock:
            self._t.append(p.t)
            self._p.append(p)
            cut = p.t - self.keep_s
            while self._t and self._t[0] < cut:
                self._t.pop(0)
                self._p.pop(0)

    def latest(self) -> RobotPose | None:
        with self._lock:
            return self._p[-1] if self._p else None

    def at(self, t: float, max_gap_s: float = 0.5) -> RobotPose | None:
        """Linear interpolation between the poses around t (yaw on the circle). None if t is outside the buffer
        or the bracketing poses are more than max_gap_s apart."""
        with self._lock:
            i = bisect.bisect_left(self._t, t)
            if i == 0 or i >= len(self._t):
                if i < len(self._t) and abs(self._t[i] - t) < 0.02:
                    return self._p[i]
                return None
            a, b = self._p[i - 1], self._p[i]
        if b.t - a.t > max_gap_s or a.frame != b.frame:
            return None
        s = (t - a.t) / (b.t - a.t) if b.t > a.t else 0.0
        dyaw = (b.yaw - a.yaw + math.pi) % (2 * math.pi) - math.pi
        lerp = lambda u, v: u + s * (v - u)  # noqa: E731
        return RobotPose(t, lerp(a.x, b.x), lerp(a.y, b.y), lerp(a.z, b.z), a.yaw + s * dyaw,
                         lerp(a.ground_z, b.ground_z), lerp(a.speed, b.speed), lerp(a.yaw_rate, b.yaw_rate),
                         a.frame, a.map_name, None)


class RobotAdapter:
    name = "robot"
    poses: PoseBuffer

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    def status(self) -> dict:
        return {}

    async def dispatch(self, event: dict, on_update) -> dict:
        """Ask the robot to check `event` (its ground point). on_update(dispatch_dict) is called as things happen.
        Returns the initial dispatch dict {status, robot, task_id, reason}."""
        raise NotImplementedError

    async def cancel(self, event: dict) -> dict:
        raise NotImplementedError


def age_s(p: RobotPose | None) -> float | None:
    return None if p is None else time.monotonic() - p.t
