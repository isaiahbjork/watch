"""Robot adapters. Heel (Unitree Go2 via Isaiah Bjorklund's Heel hub) is the first one."""
from .base import PoseBuffer, RobotAdapter, RobotPose  # noqa: F401


def make_robot(cfg: dict):
    kind = (cfg or {}).get("kind", "heel")
    if kind in ("", "none", None):
        return None
    if kind == "heel":
        from .heel import HeelAdapter
        return HeelAdapter(state_url=cfg.get("state_url", ""), dispatch_url=cfg.get("dispatch_url", ""),
                           role=cfg.get("role", "watch"), code_file=cfg.get("code_file", ""))
    raise ValueError(f"unknown robot kind {kind!r}")
