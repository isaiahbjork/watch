"""Screenshot a live page (MJPEG, WebSockets) with headless Chrome over CDP, after real wall-clock waiting.

    .venv/bin/python tools/shot.py URL OUT.png [--w 1440 --h 1000] [--wait 6] [--dark|--light]

`chrome --screenshot` fires on load and fast-forwards virtual time, so live sockets never connect; this waits.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import tempfile

import aiohttp

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


async def main(a):
    prof = tempfile.mkdtemp(prefix="shot-", dir=a.profile_dir) if a.profile_dir else tempfile.mkdtemp(prefix="shot-")
    port = 9333
    p = subprocess.Popen([CHROME, "--headless=new", "--enable-unsafe-swiftshader", "--hide-scrollbars", f"--remote-debugging-port={port}",
                          f"--user-data-dir={prof}", f"--window-size={a.w},{a.h}", "about:blank"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        async with aiohttp.ClientSession() as s:
            for _ in range(50):
                try:
                    async with s.get(f"http://127.0.0.1:{port}/json") as r:
                        tabs = await r.json()
                        page = next(t for t in tabs if t.get("type") == "page")
                        break
                except Exception:
                    await asyncio.sleep(0.2)
            async with s.ws_connect(page["webSocketDebuggerUrl"], max_msg_size=64 << 20) as ws:
                n = 0

                async def cmd(method, **params):
                    nonlocal n
                    n += 1
                    await ws.send_str(json.dumps({"id": n, "method": method, "params": params}))
                    while True:
                        m = json.loads((await ws.receive()).data)
                        if m.get("id") == n:
                            return m.get("result", {})

                await cmd("Emulation.setDeviceMetricsOverride", width=a.w, height=a.h, deviceScaleFactor=1,
                          mobile=a.w < 500)
                if a.dark or a.light:
                    await cmd("Emulation.setEmulatedMedia",
                              features=[{"name": "prefers-color-scheme", "value": "dark" if a.dark else "light"}])
                await cmd("Page.enable")
                await cmd("Runtime.enable")
                await cmd("Page.navigate", url=a.url)
                end = asyncio.get_running_loop().time() + a.wait
                while (left := end - asyncio.get_running_loop().time()) > 0:  # print page errors while waiting
                    try:
                        m = json.loads((await ws.receive(timeout=left)).data)
                    except asyncio.TimeoutError:
                        break
                    if m.get("method") == "Runtime.exceptionThrown":
                        d = m["params"]["exceptionDetails"]
                        print("page exception:", (d.get("exception") or {}).get("description", d.get("text"))[:300])
                    elif m.get("method") == "Runtime.consoleAPICalled" and m["params"]["type"] in ("error", "warning"):
                        print("console", m["params"]["type"], str([x.get("value", x.get("description")) for x in m["params"]["args"]])[:300])
                r = await cmd("Page.captureScreenshot", format="png")
                open(a.out, "wb").write(base64.b64decode(r["data"]))
                print(a.out)
    finally:
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
        shutil.rmtree(prof, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--w", type=int, default=1440)
    ap.add_argument("--h", type=int, default=1000)
    ap.add_argument("--wait", type=float, default=6)
    ap.add_argument("--dark", action="store_true")
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--profile-dir", default=None)
    asyncio.run(main(ap.parse_args()))
