"""Hikvision ISAPI javoblarini o'qish va reja bilan solishtirish."""

from app.capture.isapi import _same_subnet, _strip, findings, parse_stream, parse_time

NS = 'xmlns="http://www.hikvision.com/ver20/XMLSchema"'
STREAM = f"""<?xml version="1.0" encoding="UTF-8"?><StreamingChannel version="2.0" {NS}>
<id>101</id><Video><videoCodecType>H.264</videoCodecType><videoResolutionWidth>3840</videoResolutionWidth>
<videoResolutionHeight>2160</videoResolutionHeight><videoQualityControlType>VBR</videoQualityControlType>
<constantBitRate>4096</constantBitRate><vbrUpperCap>6144</vbrUpperCap><maxFrameRate>2000</maxFrameRate>
<GovLength>50</GovLength><SVC><enabled>true</enabled></SVC><SmartCodec><enabled>false</enabled></SmartCodec>
</Video></StreamingChannel>"""


def info(**main):
    m = {"codec": "H.265", "width": 3840, "height": 2160, "fps": 25.0, "bitrate_kbps": 8192,
         "gop": 50, "smart_codec": False, "svc": False} | main  # fmt: skip
    return {"main": m, "clock_offset_s": 0.2, "ntp": {"server": "192.168.0.10", "interval_min": 30},
            "network": {"addressing": "static", "ip": "192.168.0.21", "mask": "255.255.255.0",
                        "gateway": "192.168.0.1"},
            "image": {"wdr": "open", "ircut": "day"}}  # fmt: skip


def test_parse_stream_and_time():
    s = parse_stream(_strip(STREAM))
    assert (s.codec, s.width, s.fps, s.bitrate_kbps, s.gop, s.svc, s.smart_codec) == (
        "H.264", 3840, 20.0, 6144, 50, True, False)  # fmt: skip
    mode, t = parse_time(
        _strip(
            f"<Time {NS}><timeMode>NTP</timeMode>"
            "<localTime>2026-11-29T17:29:15+05:00</localTime></Time>"
        )
    )
    assert mode == "NTP" and t.hour == 17 and t.utcoffset().total_seconds() == 5 * 3600


def test_findings_match_plan():
    assert findings(info(), "cashier") == []
    keys = {f.key: f for f in findings(info(fps=20.0, codec="H.264", bitrate_kbps=6144,
                                            svc=True), "cashier")}  # fmt: skip
    assert {"fps", "codec", "bitrate_kbps", "svc"} <= set(keys)
    assert all(keys[k].level == "kerak" for k in ("fps", "codec", "bitrate_kbps", "svc"))
    i = info()
    i["clock_offset_s"] = -836.3
    i["network"]["gateway"] = "192.168.1.1"
    i["image"]["wdr"] = "close"
    got = {f.key: f.level for f in findings(i, "customer")}
    assert got == {"clock_offset_s": "kerak", "gateway": "tavsiya", "wdr": "tavsiya"}
    assert {f.key for f in findings(info(width=2688, height=1520), "customer")} == {"resolution"}


def test_same_subnet():
    assert _same_subnet("192.168.0.24", "192.168.1.1", "255.255.252.0")
    assert not _same_subnet("192.168.0.21", "192.168.1.1", "255.255.255.0")


def test_configure_plan_changes_only_needed_fields():
    import xml.etree.ElementTree as ET

    from tools.configure_cameras import NS as HNS
    from tools.configure_cameras import plan_ntp, plan_stream

    ET.register_namespace("", HNS)
    root = ET.fromstring(STREAM.encode())
    ch = {f: (o, n) for f, o, n in plan_stream(root, "cashier")}
    assert ch == {
        "Video/maxFrameRate": ("2000", "2500"), "Video/videoCodecType": ("H.264", "H.265"),
        "Video/SVC/enabled": ("true", "false"), "Video/vbrUpperCap": ("6144", "8192"),
        "Video/constantBitRate": ("4096", "8192"),
    }  # fmt: skip
    assert plan_stream(root, "cashier") == []  # ikkinchi marta: o'zgarish yo'q
    xml = ET.tostring(root).decode()
    assert "<maxFrameRate>2500</maxFrameRate>" in xml and "<id>101</id>" in xml
    ntp = ET.fromstring(f"<NTPServer {NS}><id>1</id><addressingFormatType>hostname"
                        "</addressingFormatType><hostName>time.windows.com</hostName>"
                        "<synchronizeInterval>30</synchronizeInterval></NTPServer>")  # fmt: skip
    got = {f: n for f, _o, n in plan_ntp(ntp, "192.168.0.27")}
    assert got == {"NTP/addressingFormatType": "ipaddress", "NTP/ipAddress": "192.168.0.27"}


def test_fps_limited_by_camera_capability():
    i = info(fps=20.0)
    i["max_fps"] = 20.0
    (f,) = findings(i, "cashier")
    assert (f.key, f.level, f.wanted) == ("fps", "tavsiya", 25)
    i["main"]["fps"] = 15.0
    (f,) = [x for x in findings(i, "cashier") if x.key == "fps"]
    assert (f.level, f.wanted) == ("kerak", 20.0)
