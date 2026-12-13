"""Frame sources. Each yields (t_monotonic, frame BGR uint8 HxWx3) at <= the requested fps.

    open_source("avf:Razer Kiyo")            macOS AVFoundation device, chosen by NAME (indexes move around)
    open_source("rtsp://cam.local/stream1")  RTSP (also rtsps://, http(s):// MJPEG or HLS: anything ffmpeg opens)
    open_source("file:clip.mp4")             a video file (paced to its own fps unless realtime=False)
    open_source("dir:frames/")               an image folder, sorted by name
    open_source("synth:")                    the built-in synthetic yard (tests / demos)

Live sources run ffmpeg as a subprocess: it decodes, drops to `fps` and hands raw BGR over a pipe, so Python
never touches the frames it would throw away. ffmpeg is LGPL/GPL depending on the build and is NOT bundled: it is
called as an external program.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("watch.sources")

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class Source:
    name = "source"
    size: tuple[int, int] = (0, 0)  # (w, h) of the frames it yields

    def read(self) -> tuple[float, np.ndarray] | None:
        """Next frame or None at end of stream. Blocks until a frame is due."""
        raise NotImplementedError

    def close(self) -> None:
        pass


def avf_devices() -> list[str]:
    """AVFoundation video device names (macOS), in ffmpeg's index order."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr
    names, video = [], False
    for line in out.splitlines():
        if "video devices" in line:
            video = True
            continue
        if "audio devices" in line:
            break
        m = re.search(r"\]\s*\[(\d+)\]\s*(.+)$", line)
        if video and m:
            names.append(m.group(2).strip())
    return names


class FfmpegSource(Source):
    """Raw BGR frames from ffmpeg at a fixed output size and rate."""

    def __init__(self, input_args: list[str], size: tuple[int, int], fps: float, name: str, probe_size=None):
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg not found on PATH")
        self.name, self.fps = name, fps
        self.in_size = probe_size or size
        self.size = size
        w, h = size
        vf = f"fps={fps}" + (f",scale={w}:{h}" if size != self.in_size else "")
        self.cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *input_args,
                    "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self._frame_bytes = w * h * 3
        self._start()

    def _start(self):
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._err: list[str] = []
        self._latest = None  # (t, frame): a reader thread keeps only the newest, so a slow consumer never sees
        self._seq = 0        # stale buffered frames (stamps stay honest for calibration)
        self._got = 0
        self._cond = threading.Condition()
        self._eof = False
        self.dropped = 0
        threading.Thread(target=self._drain, daemon=True).start()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while True:
            r = self._read_one()
            with self._cond:
                if r is None:
                    self._eof = True
                    self._cond.notify_all()
                    return
                if self._latest is not None and self._got < self._seq:
                    self.dropped += 1
                self._latest = r
                self._seq += 1
                self._cond.notify_all()

    def _drain(self):
        for line in iter(self.proc.stderr.readline, b""):
            s = line.decode(errors="replace").strip()
            if s:
                self._err.append(s)
                del self._err[:-20]

    STALL_S = 4.0         # no new frame this long after the first one: the feed is stuck, reconnect
    FIRST_FRAME_S = 20.0  # opening a camera can take a while

    def read(self):
        with self._cond:
            t0 = time.monotonic()
            while self._got >= self._seq and not self._eof:
                self._cond.wait(0.5)
                if self.proc.poll() is not None and self._got >= self._seq:
                    break
                limit = self.STALL_S if self._seq else self.FIRST_FRAME_S
                if self._got >= self._seq and time.monotonic() - t0 > limit:
                    # 12-13 Teckin cam: its RTSP server trickled ~1 KB/s for minutes (enough to beat the socket
                    # timeout) and the feed froze; kill ffmpeg so the pipeline reconnects in ~2 s
                    log.warning("%s: no frame for %.0f s, reconnecting", self.name, limit)
                    self.proc.kill()
                    break
            if self._got >= self._seq:
                return None
            self._got = self._seq
            return self._latest

    def _read_one(self):
        buf = bytearray()
        while len(buf) < self._frame_bytes:
            chunk = self.proc.stdout.read(self._frame_bytes - len(buf))
            if not chunk:
                if self._err:
                    log.warning("%s: ffmpeg ended: %s", self.name, " | ".join(self._err[-3:]))
                return None
            buf.extend(chunk)
        w, h = self.size
        return time.monotonic(), np.frombuffer(bytes(buf), np.uint8).reshape(h, w, 3).copy()

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def avf_source(device_name: str, fps: float = 30, size=(1920, 1080), mode=(1920, 1080), mode_fps=30) -> FfmpegSource:
    names = avf_devices()
    if device_name not in names:
        raise RuntimeError(f"AVFoundation device {device_name!r} not found; have {names}")
    # by name, video only (":none" = no audio). The device must be opened in a mode it supports (the Razer Kiyo
    # here: only 1920x1080@30); ffmpeg's fps filter then drops to `fps`.
    args = ["-f", "avfoundation", "-framerate", str(mode_fps), "-video_size", f"{mode[0]}x{mode[1]}",
            "-pixel_format", "nv12", "-i", f"{device_name}:none"]
    return FfmpegSource(args, tuple(size), fps, f"avf:{device_name}", probe_size=tuple(mode))


def url_source(url: str, fps: float = 30, size=(1920, 1080)) -> FfmpegSource:
    args = []
    if url.startswith(("rtsp://", "rtsps://")):
        # -timeout: a stalled camera connection (a second client, a WiFi drop) ends ffmpeg in 5 s and the pipeline
        # reconnects; without it ffmpeg waited forever and the feed sat at ~0 fps (12-13, Teckin back yard cam)
        args += ["-rtsp_transport", "tcp", "-timeout", "5000000"]
    args += ["-i", url]
    # size unknown up front: always scale to `size` (keep the stream's aspect in the config)
    return FfmpegSource(args, tuple(size), fps, url.split("@")[-1], probe_size=(-1, -1))


class FileSource(Source):
    def __init__(self, path: str, fps: float = 30, realtime: bool = True, loop: bool = False):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        self.name, self.realtime, self.loop = f"file:{Path(path).name}", realtime, loop
        self.src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.step = max(1, round(self.src_fps / fps))
        self.fps = self.src_fps / self.step
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self._next = time.monotonic()

    def read(self):
        for _ in range(self.step):
            ok, frame = self.cap.read()
            if not ok:
                if self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.cap.read()
                if not ok:
                    return None
        if self.realtime:
            self._next += 1.0 / self.fps
            time.sleep(max(0.0, self._next - time.monotonic()))
        return time.monotonic(), frame

    def close(self):
        self.cap.release()


class FolderSource(Source):
    def __init__(self, path: str, fps: float = 30, realtime: bool = True, loop: bool = False):
        self.files = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in IMG_EXT)
        if not self.files:
            raise RuntimeError(f"no images in {path}")
        self.name, self.fps, self.realtime, self.loop, self.i = f"dir:{Path(path).name}", fps, realtime, loop, 0
        first = cv2.imread(str(self.files[0]))
        self.size = (first.shape[1], first.shape[0])
        self._next = time.monotonic()

    def read(self):
        if self.i >= len(self.files):
            if not self.loop:
                return None
            self.i = 0
        frame = cv2.imread(str(self.files[self.i]))
        self.i += 1
        if self.realtime:
            self._next += 1.0 / self.fps
            time.sleep(max(0.0, self._next - time.monotonic()))
        return time.monotonic(), frame


class SynthSource(Source):
    """The synthetic yard with a sprite crossing it, for demos without a camera. Optional `scene` callable
    (i, frame) -> None draws extra things."""

    def __init__(self, fps: float = 30, realtime: bool = True, frames: int | None = None, scene=None):
        from .synth import Yard, default_camera
        self.cam = default_camera()
        self.yard = Yard(self.cam)
        self.size, self.fps, self.realtime, self.frames, self.scene = self.cam.image_size, fps, realtime, frames, scene
        self.name, self.i, self._next = "synth", 0, time.monotonic()

    def read(self):
        if self.frames is not None and self.i >= self.frames:
            return None
        f = self.yard.frame()
        if self.scene:
            self.scene(self.i, f)
        self.i += 1
        if self.realtime:
            self._next += 1.0 / self.fps
            time.sleep(max(0.0, self._next - time.monotonic()))
        return time.monotonic(), f


def open_source(spec: str, fps: float = 30, size=(1920, 1080), realtime: bool = True, loop: bool = False) -> Source:
    if spec.startswith("avf:"):
        return avf_source(spec[4:], fps=fps, size=size)
    if re.match(r"^(rtsps?|https?)://", spec):
        return url_source(spec, fps=fps, size=size)
    if spec.startswith("dir:"):
        return FolderSource(spec[4:], fps=fps, realtime=realtime, loop=loop)
    if spec.startswith("synth:"):
        scene = None
        if spec == "synth:cat":  # a CC0 cat photo walking across the yard every ~12 s (rule / dispatch demos)
            from pathlib import Path as _P
            from .synth import default_camera, paste_on_ground
            cat = cv2.imread(str(_P(__file__).resolve().parents[1] / "tests" / "fixtures" / "chelsea.png"))
            cam = default_camera()
            n = max(1, int(12 * fps))

            def scene(i, f):
                k = i % n
                if cat is not None and k < n * 0.6:
                    paste_on_ground(f, cam, cat, 3.5 + 5.0 * k / (n * 0.6), 2.5, 0.45)
        return SynthSource(fps=fps, realtime=realtime, scene=scene)
    path = spec[5:] if spec.startswith("file:") else spec
    if os.path.isdir(path):
        return FolderSource(path, fps=fps, realtime=realtime, loop=loop)
    return FileSource(path, fps=fps, realtime=realtime, loop=loop)
