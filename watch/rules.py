"""Standing orders in plain words (contract "Watch rules + agent camera access" v1.1).

    "nobody should be in the side yard today; if someone is, send the dog to photograph them"

A rule: {id, text, cameras: "all" | [camera ids], labels: [...], active_from, active_until (ISO local time or
null), zones: [polygons] | null, action: "notify" | "dispatch", cooldown_s (300), created_by, created_at,
derived_by: "claude" | "keywords", summary, fires, last_fired}.

- On creation ONE Claude call turns the text into the cheap pre-filter: COCO labels + the active window (and a
  one-line summary). Without an API key a keyword fallback does it (person words -> "person", "today" -> until
  local midnight).
- The motion gate + detector run all the time. Claude runs only on a candidate event whose camera, label, zone and
  time match an active rule outside its cooldown, and judges the snapshot against the rule text (yes/no + one line).
- Rules persist in <data>/rules.json. Expired rules stay listed (active false) for a day, then drop.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from .detector import COCO_LABELS
from .vision import MODEL, read_key

log = logging.getLogger("watch.rules")

ACTIONS = ("notify", "dispatch")
PERSON_WORDS = r"\b(no ?one|nobody|someone|somebody|anyone|anybody|person|people|intruder|stranger|kid|kids|man|woman)\b"

DERIVE_SYSTEM = (
    "You turn a home-camera standing order into a machine filter. Labels must come from the given COCO list and be "
    "the things the order is about (people words -> person; a package -> backpack, suitcase, handbag). Times are "
    "local, ISO 8601 without timezone (YYYY-MM-DDTHH:MM:SS). 'today' ends at the coming local midnight; 'tonight' "
    "runs 18:00 to 06:00 next day; no time words = active_from now and active_until null (until deleted). "
    "action is 'dispatch' if the order asks to send/use the dog or robot to go/look/photograph/check, else "
    "'notify'. summary: one short line restating the order.")
DERIVE_SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {"type": "array", "items": {"type": "string"}},
        "active_from": {"type": "string"},
        "active_until": {"type": ["string", "null"]},
        "action": {"type": "string", "enum": list(ACTIONS)},
        "summary": {"type": "string"},
    },
    "required": ["labels", "active_from", "active_until", "action", "summary"],
    "additionalProperties": False,
}
JUDGE_SYSTEM = (
    "You check one detection from a fixed home security camera against the owner's standing order. Answer whether "
    "this event is what the order is about (it breaks the order / is what they want to know about). Be strict: "
    "shadows, reflections, the owner's grey four-legged robot (it may carry a black-and-white square tag) and "
    "things outside the order do not count. line: one short sentence, what and where, never who (no guesses about "
    "identity, age, ethnicity or other personal traits).")
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"match": {"type": "boolean"}, "line": {"type": "string"}},
    "required": ["match", "line"],
    "additionalProperties": False,
}


def _iso(dt: datetime | None) -> str | None:
    return None if dt is None else dt.replace(microsecond=0).isoformat()


def _parse(s) -> datetime | None:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s))
    except ValueError:
        return None
    return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt  # compare in naive local time


def keyword_derive(text: str, now: datetime) -> dict:
    t = text.lower()
    scan = re.sub(r"\b(send|use|get|have)\s+(the|my|our)\s+(dog|robot|go2)\b", " ", t)  # the robot, not a subject
    labels = []
    if re.search(PERSON_WORDS, scan):
        labels.append("person")
    for lab in COCO_LABELS:
        if re.search(rf"\b{re.escape(lab)}s?\b", scan) and lab not in labels:
            labels.append(lab)
    if re.search(r"\b(package|parcel|delivery|box)\b", t):
        labels += [x for x in ("backpack", "suitcase", "handbag") if x not in labels]
    until = None
    if "today" in t:
        until = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    frm = now
    if "tonight" in t:
        frm = now.replace(hour=18, minute=0, second=0, microsecond=0) if now.hour < 18 else now
        until = (now + timedelta(days=1)).replace(hour=6, minute=0, second=0, microsecond=0)
    action = "dispatch" if re.search(r"\b(send|dog|robot|go (and )?(look|check)|photograph|take a (photo|picture))\b", t) \
        else "notify"
    return {"labels": labels or ["person"], "active_from": _iso(frm), "active_until": _iso(until), "action": action,
            "summary": text.strip()[:120]}


def _jpeg_b64(img, max_side):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return base64.standard_b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()


class Rules:
    def __init__(self, path: Path, client=None, now=None, max_judge_per_hour: int = 60):
        self.path = Path(path)
        self._client = client  # tests inject a fake
        self._now = now or datetime.now  # tests inject a clock (naive local time)
        self._lock = threading.Lock()
        self.rules: list[dict] = []
        self.max_judge_per_hour = max_judge_per_hour
        self._judged: list[float] = []
        self.stats = {"derive_calls": 0, "judge_calls": 0, "judge_skipped_rate": 0, "errors": 0}
        self.last_error: str | None = None
        self.on_change = None  # callable() after add/delete (pipeline label union, registration)
        if self.path.exists():
            try:
                self.rules = json.loads(self.path.read_text()).get("rules", [])
            except (ValueError, OSError):
                log.warning("rules file unreadable, starting empty")

    # storage ---------------------------------------------------------------------------------------------
    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rules": self.rules}, indent=2))
        tmp.replace(self.path)

    def _client_or_none(self):
        if self._client is not None:
            return self._client
        key = read_key()
        if not key:
            return None
        import anthropic
        self._client = anthropic.Anthropic(api_key=key, max_retries=1, timeout=60.0)
        return self._client

    def _structured(self, system, content, schema, max_tokens=2000) -> dict:
        c = self._client_or_none()
        if c is None:
            raise RuntimeError("no API key")
        resp = c.messages.create(model=MODEL, max_tokens=max_tokens, system=system,
                                 output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                                 messages=[{"role": "user", "content": content}])
        if resp.stop_reason == "refusal":
            raise RuntimeError("model declined")
        return json.loads(next((b.text for b in resp.content if b.type == "text"), "{}"))

    # public ----------------------------------------------------------------------------------------------
    def is_active(self, r: dict, now: datetime | None = None) -> bool:
        now = now or self._now()
        frm, until = _parse(r.get("active_from")), _parse(r.get("active_until"))
        if r.get("enabled") is False:  # switched off by the user (cockpit / app toggle)
            return False
        return (frm is None or frm <= now) and (until is None or now < until)

    def listing(self) -> list[dict]:
        now = self._now()
        with self._lock:
            # saved rules stay until the user deletes them (an ended window shows as not active, toggle on revives it)
            return [{**r, "active": self.is_active(r, now)} for r in self.rules]

    def active(self) -> list[dict]:
        return [r for r in self.listing() if r["active"]]

    def labels(self) -> set[str]:
        return {lab for r in self.active() for lab in r.get("labels") or []}

    def add(self, body: dict, cameras: list[str]) -> dict:
        text = str(body.get("text") or "").strip()
        if not text:
            raise ValueError("text is required")
        if len(text) > 500:
            raise ValueError("text: 500 characters at most")
        now = self._now()
        derived, how = None, "keywords"
        try:
            content = (f"Order: {text}\nNow (local): {now.strftime('%A %Y-%m-%d %H:%M')}\n"
                       f"Cameras: {', '.join(cameras) or 'one'}\nCOCO labels: {', '.join(COCO_LABELS)}")
            derived = self._structured(DERIVE_SYSTEM, content, DERIVE_SCHEMA, max_tokens=1500)
            self.stats["derive_calls"] += 1
            how = "claude"
        except Exception as e:
            self.last_error = f"derive: {type(e).__name__}"
            log.info("rule derive fell back to keywords: %s", self.last_error)
        if not derived:
            derived = keyword_derive(text, now)
        labels = [lab for lab in (derived.get("labels") or []) if lab in COCO_LABELS] or keyword_derive(text, now)["labels"]
        action = body.get("action") if body.get("action") in ACTIONS else derived.get("action")
        r = {
            "id": "r-" + uuid.uuid4().hex[:8],
            "text": text,
            "cameras": body.get("cameras") if isinstance(body.get("cameras"), list) else "all",
            "labels": body.get("labels") if isinstance(body.get("labels"), list) and body.get("labels") else labels,
            "active_from": body.get("active_from") or derived.get("active_from") or _iso(now),
            "active_until": body.get("active_until", derived.get("active_until")),
            "zones": body.get("zones") if isinstance(body.get("zones"), list) else None,
            "action": action if action in ACTIONS else "notify",
            "cooldown_s": float(body.get("cooldown_s") or 300),
            "created_by": str(body.get("created_by") or "user")[:64],
            "created_at": _iso(now),
            "derived_by": how,
            "summary": str(derived.get("summary") or text)[:160],
            "fires": 0,
            "last_fired": None,
        }
        for k in ("active_from", "active_until"):
            if r[k] is not None and _parse(r[k]) is None:
                raise ValueError(f"{k}: ISO date-time")
        with self._lock:
            self.rules.append(r)
            self._save()
        if self.on_change:
            self.on_change()
        return {**r, "active": self.is_active(r)}

    def set_enabled(self, rid: str, on: bool) -> dict | None:
        with self._lock:
            hit = next((r for r in self.rules if r["id"] == rid), None)
            if hit is not None:
                hit["enabled"] = bool(on)
                if on and not self.is_active(hit):
                    # on means on: a time window that has passed (or not started) never keeps a rule the user just
                    # switched on from firing; it runs from now until switched off (12-13: "today" rule stuck off)
                    hit["active_from"], hit["active_until"] = _iso(self._now()), None
                self._save()
        if hit is not None and self.on_change:
            self.on_change()
        return None if hit is None else {**hit, "active": self.is_active(hit)}

    def delete(self, rid: str) -> bool:
        with self._lock:
            n = len(self.rules)
            self.rules = [r for r in self.rules if r["id"] != rid]
            ok = len(self.rules) != n
            if ok:
                self._save()
        if ok and self.on_change:
            self.on_change()
        return ok

    def candidates(self, event: dict, camera_id: str, zone_check=None) -> list[dict]:
        """Active rules this event may break: camera, label, zone (foot point), outside cooldown. No Claude."""
        out, now_ts = [], time.time()
        for r in self.active():
            cams = r.get("cameras")
            if cams != "all" and camera_id not in (cams or []):
                continue
            if event.get("label") not in (r.get("labels") or []):
                continue
            if r.get("zones") and zone_check is not None and not zone_check(r["zones"], event):
                continue
            # cooldown per camera: a sighting on a second camera still fires while the first one's dispatch runs
            by_cam = r.get("last_fired_by_cam")
            last = by_cam.get(camera_id) if isinstance(by_cam, dict) else r.get("last_fired_ts")
            if last and now_ts - last < float(r.get("cooldown_s") or 300):
                continue
            out.append(r)
        return out

    def judge(self, rule: dict, event: dict, snapshot) -> dict | None:
        """Claude: does this event break the rule? {match, line} or None (no key / rate limit / error)."""
        now = time.time()
        self._judged = [t for t in self._judged if now - t < 3600]
        if len(self._judged) >= self.max_judge_per_hour:
            self.stats["judge_skipped_rate"] += 1
            return None
        self._judged.append(now)
        x0, y0, x1, y1 = [int(v) for v in event["box"]]
        H, W = snapshot.shape[:2]
        pad = int(0.3 * max(x1 - x0, y1 - y0))
        crop = snapshot[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
        boxed = snapshot.copy()
        cv2.rectangle(boxed, (x0, y0), (x1, y1), (0, 0, 255), max(2, W // 400))
        content = [
            {"type": "text", "text": f"Standing order: {rule['text']}\nDetector label: {event.get('label')} "
                                     f"({event.get('confidence', 0):.2f}). Time now: "
                                     f"{datetime.now().strftime('%A %H:%M')}. Full view, detection boxed in red:"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _jpeg_b64(boxed, 1280)}},
            {"type": "text", "text": "Close-up:"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": _jpeg_b64(crop if crop.size else snapshot, 640)}},
        ]
        try:
            out = self._structured(JUDGE_SYSTEM, content, JUDGE_SCHEMA)
            self.stats["judge_calls"] += 1
        except Exception as e:
            self.stats["errors"] += 1
            self.last_error = f"judge: {type(e).__name__}"
            log.warning("rule judge failed: %s", self.last_error)
            return None
        return {"match": bool(out.get("match")), "line": str(out.get("line") or "")[:200]}

    def fired(self, rid: str, camera_id: str | None = None):
        with self._lock:
            for r in self.rules:
                if r["id"] == rid:
                    r["fires"] = int(r.get("fires") or 0) + 1
                    r["last_fired"] = _iso(self._now())
                    r["last_fired_ts"] = time.time()
                    if camera_id:
                        by_cam = r.get("last_fired_by_cam") if isinstance(r.get("last_fired_by_cam"), dict) else {}
                        by_cam[camera_id] = r["last_fired_ts"]
                        r["last_fired_by_cam"] = by_cam
            self._save()

    def status(self) -> dict:
        return {"total": len(self.rules), "active": len(self.active()), **self.stats, "last_error": self.last_error}
