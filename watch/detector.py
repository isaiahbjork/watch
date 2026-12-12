"""Object detector: D-FINE-N (COCO, Apache-2.0) on onnxruntime (MIT), CPU, few threads.

Adapted from Isaiah Bjorklund's `core/adapters_svc/detectors.py` (Sinew Motion robotics repo, same author), which
verified the licence chain: weights onnx-community/dfine-nano-coco-ONNX, an ONNX export of
ustc-community/dfine-nano-coco (HF conversion of the D-FINE authors' dfine_n_coco.pth, Apache-2.0).
D-FINE: Peng et al. 2024, https://github.com/Peterande/D-FINE (Apache-2.0).
Ultralytics / YOLO is deliberately NOT used (AGPL-3.0).

Weights are fetched once (pinned commit + sha256) into ~/.cache/watch/models (or $WATCH_MODEL_DIR), never the repo.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("watch.detector")

COCO_LABELS = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

DFINE_N = {
    "file": "dfine_n_coco.onnx",
    "url": "https://huggingface.co/onnx-community/dfine-nano-coco-ONNX/resolve/"
           "89df95b0e8575ff9879f13351bafe69bbe8e6823/onnx/model.onnx",
    "sha256": "f7febe9695cd6f71120abbeb0642d3d6b6c6bcc36f0ba1d79b66d302b5860814",
    "license": "Apache-2.0",
}

# Things worth a robot trip by default. Everything else COCO knows is ignored unless configured.
DEFAULT_LABELS = ("person", "dog", "cat", "bird", "bicycle", "car", "motorcycle", "truck", "bear", "horse",
                  "sheep", "cow", "backpack", "suitcase", "handbag", "sports ball")


@dataclass(frozen=True)
class Box:
    label: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-centre: where the thing touches the ground (if it stands on the ground)."""
        return (self.x0 + self.x1) / 2.0, self.y1

    def shifted(self, dx, dy, s=1.0) -> "Box":
        return Box(self.label, self.confidence, self.x0 * s + dx, self.y0 * s + dy, self.x1 * s + dx, self.y1 * s + dy)

    def as_list(self):
        return [round(self.x0, 1), round(self.y0, 1), round(self.x1, 1), round(self.y1, 1)]


def model_dir() -> Path:
    if os.environ.get("WATCH_MODEL_DIR"):
        return Path(os.environ["WATCH_MODEL_DIR"])
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "watch" / "models"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_weights(spec=DFINE_N) -> Path:
    """Path to verified weights; downloads once. Reuses an identical file from other local caches if present."""
    d = model_dir()
    p = d / spec["file"]
    if p.exists() and _sha256(p) == spec["sha256"]:
        return p
    for other in (Path.home() / ".cache" / "pwos" / "models" / spec["file"],):
        if other.exists() and _sha256(other) == spec["sha256"]:
            d.mkdir(parents=True, exist_ok=True)
            try:
                os.link(other, p)
            except OSError:
                p.write_bytes(other.read_bytes())
            return p
    d.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    log.info("downloading %s", spec["url"])
    urllib.request.urlretrieve(spec["url"], tmp)
    if _sha256(tmp) != spec["sha256"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("weights sha256 mismatch")
    tmp.rename(p)
    return p


class DFineDetector:
    """D-FINE-N. detect(bgr) -> [Box] in the input's pixels. Pre/post as the checkpoint's processor: resize to
    640x640 bilinear, RGB 0-1, no mean/std; sigmoid scores; boxes are normalised cx, cy, w, h. One label per query,
    same-label duplicates (IoU > 0.7) dropped."""

    size = 640
    dup_iou = 0.7

    def __init__(self, model_path: str | None = None, min_confidence: float = 0.4, threads: int = 2,
                 labels=DEFAULT_LABELS):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path or fetch_weights()), sess_options=so,
                                          providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        self.min_confidence = min_confidence
        self.labels = set(labels) if labels else None
        self.name = "D-FINE-N COCO (onnxruntime CPU)"
        self._lock = threading.Lock()
        self.last_ms: float | None = None

    def detect(self, bgr: np.ndarray) -> list[Box]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = np.ascontiguousarray((rgb.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None])
        t = time.monotonic()
        with self._lock:
            logits, boxes = self._sess.run(None, {self._input: x})
        self.last_ms = (time.monotonic() - t) * 1e3
        scores = 1.0 / (1.0 + np.exp(-logits[0].astype(np.float64)))
        cls = scores.argmax(axis=1)
        conf = scores[np.arange(scores.shape[0]), cls]
        keep = np.nonzero(conf >= self.min_confidence)[0]
        keep = keep[np.argsort(-conf[keep])]
        out: list[Box] = []
        for q in keep.tolist():
            label = COCO_LABELS[int(cls[q])] if int(cls[q]) < len(COCO_LABELS) else str(int(cls[q]))
            if self.labels is not None and label not in self.labels:
                continue
            cx, cy, bw, bh = boxes[0, q].tolist()
            b = Box(label, float(conf[q]), max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h),
                    min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h))
            if b.x1 - b.x0 < 2 or b.y1 - b.y0 < 2:
                continue
            if any(o.label == b.label and iou(o, b) > self.dup_iou for o in out):
                continue
            out.append(b)
        return out


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    u = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter
    return inter / u if u > 0 else 0.0


class MotionOnlyDetector:
    """Fallback when no model is wanted: every motion region becomes a box labelled 'motion'."""
    name = "motion only"
    last_ms = 0.0

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        return [Box("motion", 0.5, 0, 0, w, h)]
