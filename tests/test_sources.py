import asyncio
import shutil
import subprocess

import pytest
from aiohttp.test_utils import TestServer

from watch.sources import FfmpegSource, FolderSource, url_source

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def test_ffmpeg_file_source_drops_to_fps_and_latest(tmp_path):
    clip = tmp_path / "t.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30", "-t", "3",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    src = FfmpegSource(["-re", "-i", str(clip)], (320, 180), 5, "clip", probe_size=(640, 360))
    frames = []
    while (r := src.read()) is not None:
        frames.append(r)
    src.close()
    assert 10 <= len(frames) <= 16 and frames[0][1].shape == (180, 320, 3)
    assert all(b[0] > a[0] for a, b in zip(frames, frames[1:]))


def test_http_mjpeg_source_reads_watch_own_stream(tmp_path):
    """HTTP MJPEG ingestion, against Watch's own /video.mjpeg (synthetic yard)."""
    from tests.test_server import make

    async def go():
        app, _ = make(tmp_path, camera={"warmup_s": 0})
        app.pipe.source_factory = lambda: __import__("watch.sources", fromlist=["SynthSource"]).SynthSource(fps=8)
        srv = TestServer(app.make_app())
        await srv.start_server()
        try:
            src = url_source(str(srv.make_url("/video.mjpeg")), fps=4, size=(480, 270))
            loop = asyncio.get_running_loop()
            got = [await loop.run_in_executor(None, src.read) for _ in range(3)]
            src.close()
            assert all(g is not None and g[1].shape == (270, 480, 3) for g in got)
        finally:
            await srv.close()
    asyncio.run(go())


def test_folder_source(tmp_path):
    import cv2
    import numpy as np
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i:03d}.png"), np.full((20, 30, 3), i * 50, np.uint8))
    s = FolderSource(str(tmp_path), realtime=False)
    vals = [int(s.read()[1][0, 0, 0]) for _ in range(3)]
    assert vals == [0, 50, 100] and s.read() is None
