"""Find cameras to add: local AVFoundation devices, and on the LAN ONVIF cameras (WS-Discovery multicast probe) and
mDNS-advertised RTSP/camera services (macOS `dns-sd`). Read-only, a couple of seconds, no port scanning.

ONVIF/mDNS give a host, not a stream URL: the user still enters the camera's RTSP URL (and login) when adding it.
"""
from __future__ import annotations

import asyncio
import re
import shutil
import socket
import uuid
from urllib.parse import urlsplit

PROBE = """<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope" xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
<e:Header><w:MessageID>uuid:{mid}</w:MessageID><w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
<w:Action e:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action></e:Header>
<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body></e:Envelope>"""


def onvif_probe(timeout: float = 2.0) -> list[dict]:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
    s.settimeout(0.3)
    found: dict[str, dict] = {}
    try:
        s.sendto(PROBE.format(mid=uuid.uuid4()).encode(), ("239.255.255.250", 3702))
        import time
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                data, (ip, _) = s.recvfrom(65535)
            except socket.timeout:
                continue
            txt = data.decode(errors="replace")
            xaddrs = re.findall(r"<[^>]*XAddrs>([^<]+)<", txt)
            scopes = " ".join(re.findall(r"<[^>]*Scopes>([^<]+)<", txt))
            name = re.search(r"onvif://www\.onvif\.org/name/(\S+)", scopes)
            hw = re.search(r"onvif://www\.onvif\.org/hardware/(\S+)", scopes)
            found[ip] = {"host": ip, "xaddrs": xaddrs[0].split() if xaddrs else [],
                         "name": name.group(1).replace("%20", " ") if name else None,
                         "hardware": hw.group(1).replace("%20", " ") if hw else None,
                         "hint": f"rtsp://<user>:<password>@{ip}:554/<stream path from the camera's app>"}
    except OSError:
        pass
    finally:
        s.close()
    return list(found.values())


async def mdns_browse(timeout: float = 2.0) -> list[dict]:
    """macOS `dns-sd -B` for RTSP and common camera service types (runs until killed: we stop it)."""
    if not shutil.which("dns-sd"):
        return []
    out = []
    for stype in ("_rtsp._tcp", "_onvif._tcp", "_axis-video._tcp"):
        p = await asyncio.create_subprocess_exec("dns-sd", "-B", stype, "local", stdout=asyncio.subprocess.PIPE,
                                                 stderr=asyncio.subprocess.DEVNULL)
        try:
            data = await asyncio.wait_for(p.stdout.read(65536), timeout / 3)
        except asyncio.TimeoutError:
            data = b""
        finally:
            if p.returncode is None:
                p.kill()
            await p.wait()
        if not data:
            continue
        for line in data.decode(errors="replace").splitlines():
            m = re.search(r"\s(Add)\s+\d+\s+\d+\s+\S+\s+(\S+)\s+(.+)$", line)
            if m:
                out.append({"type": m.group(2).rstrip("."), "name": m.group(3).strip()})
    return out


async def discover(used_sources: set[str] = frozenset(), timeout: float = 2.5) -> dict:
    from .sources import avf_devices
    loop = asyncio.get_running_loop()
    avf_task = loop.run_in_executor(None, avf_devices)
    onvif_task = loop.run_in_executor(None, onvif_probe, timeout)
    mdns = await mdns_browse(timeout)
    try:
        avf = await asyncio.wait_for(avf_task, 10)
    except Exception:
        avf = []
    onvif = await onvif_task
    used_hosts = {urlsplit(u).hostname for u in used_sources if "://" in u}
    return {
        "avfoundation": [{"name": n, "source": f"avf:{n}", "used": f"avf:{n}" in used_sources}
                         for n in avf if not n.lower().startswith("capture screen")],
        "onvif": [{**o, "used": o["host"] in used_hosts} for o in onvif],
        "mdns": mdns,
    }
