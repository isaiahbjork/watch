"""Optional Claude check on each event: "is this worth sending the robot?" plus a one-line description.

Off by default. When on, the event snapshot (exclude zones already blacked out) and a crop of the detection go to
the Anthropic API: that is the only time a camera image leaves the machine. Model claude-opus-5-5, low effort.
The API key is read from ~/.anthropic_api_key (or $WATCH_ANTHROPIC_KEY_FILE) when a check runs; it is never
printed, logged or stored elsewhere.

Rate limit: at most one call per `min_interval_s` and `max_per_hour` per hour; above that the event keeps the
detector's verdict. Cache: a similar event (same label, same 1 m ground cell or similar crop, within `cache_s`)
reuses the earlier answer without a call.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("watch.vision")

MODEL = "claude-opus-5-5"

SYSTEM = (
    "You review detections from a fixed home security camera. The owner has a quadruped robot that can walk over "
    "and look. Decide whether this detection is worth sending the robot to check, and describe it in one short line "
    "(max 90 characters) saying what it is and where in the scene it is. Describe what and where, never who: no "
    "guesses about a person's identity, age, ethnicity or other personal traits. Worth sending: an unfamiliar "
    "person, an animal, a package or object that appeared, anything that looks out of place. Not worth sending: "
    "nothing visible, shadows, swaying plants, light changes, a parked car that is clearly just parked, the "
    "robot itself (a grey four-legged robot, possibly with a black-and-white square tag on its back)."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "worth_sending": {"type": "boolean"},
        "description": {"type": "string"},
        "label": {"type": "string"},
    },
    "required": ["worth_sending", "description", "label"],
    "additionalProperties": False,
}


def dhash(img: np.ndarray, n: int = 8) -> int:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img, (n + 1, n))
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _jpeg_b64(img: np.ndarray, max_side: int, q: int = 80) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return base64.standard_b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()).decode()


def read_key() -> str | None:
    p = Path(os.environ.get("WATCH_ANTHROPIC_KEY_FILE") or Path.home() / ".anthropic_api_key")
    try:
        k = p.read_text().strip()
    except OSError:
        return None
    return k or None


class ClaudeJudge:
    def __init__(self, enabled: bool = False, min_interval_s: float = 20.0, max_per_hour: int = 30,
                 cache_s: float = 600.0, client=None):
        self.enabled = enabled
        self.min_interval_s, self.max_per_hour, self.cache_s = min_interval_s, max_per_hour, cache_s
        self._client = client  # tests inject a fake
        self._calls: deque[float] = deque()
        self._cache: list[dict] = []  # {t, label, cell, hash, result}
        self._lock = threading.Lock()
        self.stats = {"calls": 0, "cached": 0, "rate_limited": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0}
        self.last_error: str | None = None

    def status(self) -> dict:
        return {"enabled": self.enabled, "model": MODEL, "key": read_key() is not None, **self.stats,
                "last_error": self.last_error}

    def _get_client(self):
        if self._client is None:
            key = read_key()
            if not key:
                raise RuntimeError("no API key in ~/.anthropic_api_key")
            import anthropic
            self._client = anthropic.Anthropic(api_key=key, max_retries=1, timeout=60.0)
        return self._client

    def _lookup(self, label, cell, h, now):
        self._cache = [c for c in self._cache if now - c["t"] <= self.cache_s]
        for c in self._cache:
            if c["label"] == label and (c["cell"] == cell and cell is not None or bin(c["hash"] ^ h).count("1") <= 6):
                return c["result"]
        return None

    def judge(self, snapshot: np.ndarray, box, label: str, ground_xy=None, now: float | None = None) -> dict | None:
        """Returns {worth_sending, description, label, source: "claude"|"cache"} or None (off / rate limited /
        error: the caller keeps its own verdict)."""
        if not self.enabled:
            return None
        now = time.time() if now is None else now
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        H, W = snapshot.shape[:2]
        pad = int(0.3 * max(x1 - x0, y1 - y0))
        crop = snapshot[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
        if crop.size == 0:
            crop = snapshot
        h = dhash(crop)
        cell = (round(ground_xy[0]), round(ground_xy[1])) if ground_xy else None
        with self._lock:
            hit = self._lookup(label, cell, h, now)
            if hit is not None:
                self.stats["cached"] += 1
                return {**hit, "source": "cache"}
            while self._calls and now - self._calls[0] > 3600:
                self._calls.popleft()
            if (self._calls and now - self._calls[-1] < self.min_interval_s) or len(self._calls) >= self.max_per_hour:
                self.stats["rate_limited"] += 1
                return None
            self._calls.append(now)
        annotated = snapshot.copy()
        cv2.rectangle(annotated, (x0, y0), (x1, y1), (0, 0, 255), max(2, W // 400))
        where = f" Estimated ground position in the robot's map: ({ground_xy[0]:.1f}, {ground_xy[1]:.1f}) m." \
            if ground_xy else ""
        content = [
            {"type": "text", "text": "Full camera view, detection boxed in red (black areas are privacy masks):"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": _jpeg_b64(annotated, 1280)}},
            {"type": "text", "text": "Close-up of the detection:"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _jpeg_b64(crop, 640)}},
            {"type": "text", "text": f"Local detector label: {label}.{where} Answer in the JSON schema."},
        ]
        try:
            client = self._get_client()
            resp = client.messages.create(
                model=MODEL, max_tokens=4000, system=SYSTEM,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": content}],
            )
            if resp.stop_reason == "refusal":
                raise RuntimeError("model declined")
            text = next((b.text for b in resp.content if b.type == "text"), "")
            out = json.loads(text)
            u = getattr(resp, "usage", None)
            if u is not None:
                self.stats["input_tokens"] += int(getattr(u, "input_tokens", 0) or 0)
                self.stats["output_tokens"] += int(getattr(u, "output_tokens", 0) or 0)
        except Exception as e:  # never let the judge stop the pipeline; never log the key (it is not in e)
            self.stats["errors"] += 1
            self.last_error = type(e).__name__ + (f" {getattr(e, 'status_code', '')}" if hasattr(e, "status_code") else "")
            log.warning("claude check failed: %s", self.last_error)
            return None
        res = {"worth_sending": bool(out.get("worth_sending")),
               "description": str(out.get("description") or "")[:120],
               "label": str(out.get("label") or label)[:40], "model": MODEL}
        self.stats["calls"] += 1
        with self._lock:
            self._cache.append({"t": now, "label": label, "cell": cell, "hash": h, "result": res})
        return {**res, "source": "claude"}
