"""Hikvision ISAPI: kamera ma'lumotlarini o'qish va reja bilan solishtirish (T3.1, T3.2).

Bu modul faqat o'qiydi. Sozlamani o'zgartirish (`apply_*`) alohida va faqat foydalanuvchi
ruxsati bilan chaqiriladi. Login/parol `.env` dan (`app.capture.cameras.credentials`).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import httpx

# Reja (docs/REJA.md, T3.2): har rol uchun kerakli asosiy oqim
WANTED = {
    "fps": 25,
    "codec": "H.265",
    "min_bitrate_kbps": {"general": 8192, "customer": 6144, "cashier": 8192},
    "max_clock_offset_s": 1.0,
}


def _strip(xml: str) -> ET.Element:
    xml = re.sub(r'\sxmlns="[^"]+"', "", xml, count=0)
    return ET.fromstring(xml.encode())


def _t(el: ET.Element | None, path: str, default: str | None = None) -> str | None:
    if el is None:
        return default
    x = el.find(path)
    return x.text.strip() if x is not None and x.text else default


def _i(el, path) -> int | None:
    v = _t(el, path)
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


class HikClient:
    def __init__(self, host: str, user: str, password: str, timeout: float = 8.0, port: int = 80):
        self.base = f"http://{host}:{port}"
        self.c = httpx.Client(auth=httpx.DigestAuth(user, password), timeout=timeout)

    def __enter__(self) -> HikClient:
        return self

    def __exit__(self, *a) -> None:
        self.c.close()

    def get(self, path: str) -> ET.Element:
        r = self.c.get(self.base + path)
        if r.status_code == 401:
            raise PermissionError("Login yoki parol noto'g'ri (401)")
        r.raise_for_status()
        return _strip(r.text)


@dataclass
class StreamCfg:
    codec: str | None
    width: int | None
    height: int | None
    fps: float | None
    rate_control: str | None
    bitrate_kbps: int | None
    gop: int | None
    smart_codec: bool | None
    svc: bool | None


def parse_stream(el: ET.Element) -> StreamCfg:
    v = el.find("Video")
    fr = _i(v, "maxFrameRate")
    rc = _t(v, "videoQualityControlType")
    br = _i(v, "vbrUpperCap") if rc == "VBR" else _i(v, "constantBitRate")
    sc = _t(v, "SmartCodec/enabled")
    svc = _t(v, "SVC/enabled")
    return StreamCfg(
        codec=_t(v, "videoCodecType"), width=_i(v, "videoResolutionWidth"),
        height=_i(v, "videoResolutionHeight"), fps=fr / 100 if fr else None, rate_control=rc,
        bitrate_kbps=br, gop=_i(v, "GovLength"),
        smart_codec=None if sc is None else sc == "true",
        svc=None if svc is None else svc == "true",
    )  # fmt: skip


def parse_time(el: ET.Element) -> tuple[str | None, datetime | None]:
    lt = _t(el, "localTime")
    try:
        return _t(el, "timeMode"), datetime.fromisoformat(lt) if lt else None
    except ValueError:
        return _t(el, "timeMode"), None


def read_camera(cli: HikClient) -> dict[str, Any]:
    """Hamma ma'lumot bitta lug'atda (JSON'ga yoziladi)."""
    dev = cli.get("/ISAPI/System/deviceInfo")
    t_before = datetime.now().astimezone()
    mode, cam_time = parse_time(cli.get("/ISAPI/System/time"))
    t_after = datetime.now().astimezone()
    server_mid = t_before + (t_after - t_before) / 2
    ntp = cli.get("/ISAPI/System/time/ntpServers").find("NTPServer")
    img = cli.get("/ISAPI/Image/channels/1")
    net = cli.get("/ISAPI/System/Network/interfaces/1/ipAddress")
    main = parse_stream(cli.get("/ISAPI/Streaming/channels/101"))
    max_fps = None
    try:
        cap = cli.get("/ISAPI/Streaming/channels/101/capabilities").find("Video/maxFrameRate")
        if cap is not None and cap.get("opt"):
            max_fps = max(int(x) for x in cap.get("opt").split(",")) / 100
    except Exception:  # noqa: BLE001
        max_fps = None
    sub = parse_stream(cli.get("/ISAPI/Streaming/channels/102"))
    return {
        "vendor": "Hikvision",
        "model": _t(dev, "model"),
        "serial": _t(dev, "serialNumber"),
        "firmware": f"{_t(dev, 'firmwareVersion')} {_t(dev, 'firmwareReleasedDate') or ''}".strip(),
        "mac": _t(dev, "macAddress"),
        "main": asdict(main),
        "max_fps": max_fps,  # joriy o'lchamda kamera bera oladigan eng katta kadr tezligi
        "sub": asdict(sub),
        "time_mode": mode,
        "clock_offset_s": round((cam_time - server_mid).total_seconds(), 1) if cam_time else None,
        "ntp": {
            "server": _t(ntp, "hostName") or _t(ntp, "ipAddress"),
            "interval_min": _i(ntp, "synchronizeInterval"),
        },
        "image": {
            "wdr": _t(img, "WDR/mode"),
            "ircut": _t(img, "IrcutFilter/IrcutFilterType"),
            "supplement_light": _t(img, "SupplementLight/supplementLightMode"),
        },
        "network": {
            "addressing": _t(net, "addressingType"),
            "ip": _t(net, "ipAddress"),
            "mask": _t(net, "subnetMask"),
            "gateway": _t(net, "DefaultGateway/ipAddress"),
        },
    }


@dataclass
class Finding:
    key: str
    current: Any
    wanted: Any
    level: str  # "kerak" (rejaga zid) | "tavsiya" | "ok"
    note: str


def _same_subnet(ip: str, gw: str, mask: str) -> bool:
    def n(x):
        return [int(p) for p in x.split(".")]

    try:
        return all((a & m) == (b & m) for a, b, m in zip(n(ip), n(gw), n(mask), strict=True))
    except (ValueError, AttributeError):
        return True


def findings(info: dict[str, Any], role: str) -> list[Finding]:
    """Joriy sozlama va reja farqlari (T3.2 ro'yxati)."""
    out: list[Finding] = []
    m = info["main"]
    want_fps = min(WANTED["fps"], info.get("max_fps") or WANTED["fps"])
    if (m.get("fps") or 0) < want_fps:
        out.append(Finding("fps", m.get("fps"), want_fps, "kerak",
                           "Kassa kameralari 25 kadr/s (qo'l harakati uchun)"))  # fmt: skip
    elif want_fps < WANTED["fps"]:
        out.append(Finding("fps", m.get("fps"), WANTED["fps"], "tavsiya",
                           f"{m.get('width')}x{m.get('height')} da kamera ko'pi bilan "
                           f"{want_fps:g} kadr/s beradi; 25 uchun 2688x1520 kerak"))  # fmt: skip
    if m.get("codec") != WANTED["codec"]:
        out.append(Finding("codec", m.get("codec"), WANTED["codec"], "kerak",
                           "H.265: bir xil sifatda ~2 baravar kam joy"))  # fmt: skip
    if role == "customer" and (m.get("width") or 0) < 3840:
        out.append(Finding("resolution", f"{m.get('width')}x{m.get('height')}", "3840x2160",
                           "tavsiya", "Yuz kattaroq, lekin 4K da 20 kadr/s"))  # fmt: skip
    want_br = WANTED["min_bitrate_kbps"].get(role, 6144)
    if (m.get("bitrate_kbps") or 0) < want_br:
        out.append(Finding("bitrate_kbps", m.get("bitrate_kbps"), want_br, "kerak",
                           "Mayda buyum va pul uchun bitrate yetarli bo'lsin"))  # fmt: skip
    if m.get("smart_codec"):
        out.append(Finding("smart_codec", True, False, "kerak",
                           "Smart codec harakatsiz joyni xiralashtiradi"))  # fmt: skip
    if m.get("svc"):
        out.append(Finding("svc", True, False, "kerak",
                           "SVC kadrlarni tashlab yuborishi mumkin"))  # fmt: skip
    gop = m.get("gop") or 0
    if gop and m.get("fps") and gop / max(m["fps"], 1) > 2.5:
        out.append(
            Finding("gop", gop, 50, "tavsiya", "I-kadr oralig'i ~2 s (klip kesish aniqligi)")
        )
    off = info.get("clock_offset_s")
    if off is not None and abs(off) > WANTED["max_clock_offset_s"]:
        out.append(Finding("clock_offset_s", off, 0, "kerak",
                           f"Kamera soati {abs(off):.0f} s {'oldinda' if off > 0 else 'orqada'}; "
                           "NTP serverni lokal serverga (Ubuntu) qaratish kerak"))  # fmt: skip
    if (info.get("ntp") or {}).get("interval_min", 0) and info["ntp"]["interval_min"] > 60:
        out.append(Finding("ntp_interval_min", info["ntp"]["interval_min"], 30, "tavsiya",
                           "NTP sinxronizatsiyasi tez-tez bo'lsin"))  # fmt: skip
    net = info.get("network") or {}
    if net.get("addressing") != "static":
        out.append(Finding("addressing", net.get("addressing"), "static", "kerak", "Qat'iy IP"))
    if net.get("gateway") and not _same_subnet(net["ip"], net["gateway"], net["mask"]):
        out.append(Finding("gateway", net["gateway"], "shu tarmoqdagi manzil", "tavsiya",
                           f"Shlyuz {net['ip']}/{net['mask']} tarmog'ida emas: NTP/internet "
                           "ishlamasligi mumkin"))  # fmt: skip
    img = info.get("image") or {}
    if img.get("wdr") == "close" and role in ("cashier", "customer"):
        out.append(Finding("wdr", "o'chiq", "yoqilgan", "tavsiya",
                           "Kadrda deraza bor: yorug' fonda yuz va qo'l qorayib qolmasin "
                           "(kunduzgi kadrni ko'rib hal qilinadi)"))  # fmt: skip
    if role == "general" and img.get("ircut") == "auto":
        out.append(
            Finding(
                "ircut",
                "auto",
                "ish vaqtida rangli",
                "tavsiya",
                "Umumiy kamera kiyim rangi uchun ish vaqtida rangli rejimda qolsin",
            )
        )
    return out


def probe_camera(cam, settings) -> dict[str, Any]:
    """ISAPI + ffprobe (asosiy va qo'shimcha oqim) -> `cameras.info` uchun lug'at."""
    from dataclasses import asdict as _asdict

    from app.capture.cameras import credentials, source_config
    from app.capture.source import probe

    info: dict[str, Any] = {"probed_at": datetime.now().astimezone().isoformat()}
    user, pwd, _ = credentials(cam, settings)
    try:
        with HikClient(cam.host, user, pwd) as cli:
            info["isapi"] = read_camera(cli)
        info["findings"] = [_asdict(f) for f in findings(info["isapi"], cam.role.value)]
    except Exception as e:  # noqa: BLE001 - boshqa ishlab chiqaruvchi yoki xato
        info["isapi_error"] = str(e)[:300]
    streams = {}
    for name, sub in (("main", False), ("sub", True)):
        try:
            s = probe(source_config(cam, settings, sub=sub))
            streams[name] = {"codec": s.codec, "width": s.width, "height": s.height,
                             "fps": round(s.fps, 2)}  # fmt: skip
        except Exception as e:  # noqa: BLE001
            streams[name] = {"error": str(e)[:200]}
    info["streams"] = streams
    return info
