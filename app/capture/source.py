"""Video manbalari: RTSP kamera, video fayl, veb-kamera.

Hammasi bitta interfeys orqali o'qiladi: FFmpeg jarayoni kadrlarni stdout'ga chiqaradi,
alohida oqim (thread) ularni o'qib eng oxirgi kadrni (BGR) saqlaydi.

NVIDIA GPU bo'lsa dekodlash (NVDEC) va kichraytirish (`scale_cuda`) GPU'da bajariladi, kadr
NV12 bo'lib keladi va BGR ga OpenCV'da aylantiriladi. Avval 4K kadr CPU'ga tushirilib, u yerda
kichraytirilib BGR qilinardi: kamera boshiga ~0.6 yadro, endi ~0.1 (o'lchov: 2026-12-03).
GPU yo'li ishlamasa (kodek yoki filtr yo'q) shu manba CPU yo'li bilan qayta ulanadi.

Manba uzilsa (kamera o'chsa, tarmoq uzilsa) avtomatik qayta ulanadi, kutish vaqti
asta-sekin oshadi (1 s dan 30 s gacha).

Kadr vaqti: hozircha kadr qabul qilingan paytdagi tizim vaqti va oqim boshidan beri
o'tgan PTS bo'yicha hisoblanadi. RTCP asosidagi kameralararo sinxronizatsiya T3.4 da.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from enum import StrEnum
from urllib.parse import quote

import cv2
import numpy as np
from loguru import logger

from app.capture.ffbin import ffmpeg_bin


class SourceKind(StrEnum):
    rtsp = "rtsp"
    file = "file"
    webcam = "webcam"


# Hikvision: /Streaming/Channels/<kanal><oqim>, oqim 01 = asosiy, 02 = qo'shimcha
HIKVISION_MAIN = "/Streaming/Channels/{channel}01"
HIKVISION_SUB = "/Streaming/Channels/{channel}02"


def build_rtsp_url(
    host: str,
    *,
    channel: int = 1,
    sub: bool = False,
    port: int = 554,
    user: str = "",
    password: str = "",
    path: str | None = None,
) -> str:
    """IP + kanal bo'yicha RTSP manzil. `path` berilsa (masalan ONVIF'dan) shu ishlatiladi."""
    if path is None:
        path = (HIKVISION_SUB if sub else HIKVISION_MAIN).format(channel=channel)
    if not path.startswith("/"):
        path = "/" + path
    auth = ""
    if user:
        auth = quote(user, safe="") + (":" + quote(password, safe="") if password else "") + "@"
    return f"rtsp://{auth}{host}:{port}{path}"


def with_credentials(url: str, user: str, password: str) -> str:
    """To'liq RTSP manzilga login/parol qo'shadi (manzilda allaqachon bo'lmasa)."""
    if not user or "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    if "@" in rest.split("/", 1)[0]:
        return url
    auth = quote(user, safe="") + (":" + quote(password, safe="") if password else "")
    return f"{scheme}://{auth}@{rest}"


_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^:/@\s]+):([^@\s]+)@")


def redact_text(text: str) -> str:
    """Istalgan matndagi (masalan ffmpeg xato xabari) `sxema://login:parol@` ni yashiradi."""
    return _CRED_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}:***@", text or "")


def redact_url(url: str) -> str:
    """Loglar va UI uchun: paroli yashirilgan manzil."""
    if "://" in url and "@" in url.split("://", 1)[1].split("/", 1)[0]:
        scheme, rest = url.split("://", 1)
        creds, tail = rest.split("@", 1)
        user = creds.split(":", 1)[0]
        return f"{scheme}://{user}:***@{tail}"
    return url


@dataclass
class SourceConfig:
    kind: SourceKind
    uri: str  # RTSP manzil, fayl yo'li yoki /dev/videoN
    width: int | None = None  # chiqish o'lchami (None = asl o'lcham)
    height: int | None = None
    fps: float | None = None  # chiqish kadr tezligini cheklash
    hwaccel: bool = True
    realtime: bool = True  # fayl: haqiqiy tezlikda o'qish (kamera kabi)
    loop: bool = True  # fayl: oxiriga yetganda boshidan
    name: str = ""


@dataclass
class StreamInfo:
    width: int
    height: int
    fps: float
    codec: str
    full_range: bool = False  # yuvj420p / color_range=pc (kameralarda ko'p): 0..255 yorqinlik


GPU_RETRY_S = 600.0  # GPU yo'li ishlamagan manbada shundan keyin yana sinab ko'riladi
GPU_CODECS = {"h264", "hevc", "av1", "vp9"}  # NVDEC + scale_cuda yo'li sinalgan kodeklar
# FFmpeg ba'zan uzilishdan keyin xato bermay osilib qoladi (jarayon tirik, kadr yo'q, RTSP
# `-timeout` ham ishlamaydi: 2026-12-06 da kassir va umumiy kamera shunday to'xtab qolgan).
# Shuncha vaqt kadr kelmasa jarayon o'ldiriladi va manba qayta ulanadi.
STALL_FIRST_S = 30.0  # ulangandan keyin birinchi kadrgacha (GPU tayyorlanishi bilan)
STALL_S = 15.0  # kadrlar orasida
# to'liq diapazonli (0..255) YUV -> OpenCV kutadigan cheklangan (16..235 / 16..240) diapazon
_Y = np.arange(256)
_LUT_Y = np.clip(np.round(16 + _Y * 219 / 255), 0, 255).astype(np.uint8)
_LUT_C = np.clip(np.round(128 + (_Y - 128) * 224 / 255), 0, 255).astype(np.uint8)


def nv12_to_bgr(buf: bytearray, w: int, h: int, full_range: bool) -> np.ndarray:
    """ffmpeg'dan kelgan NV12 kadr -> BGR (swscale natijasiga mos: o'rtacha farq ~1 daraja)."""
    yuv = np.frombuffer(buf, np.uint8).reshape(h * 3 // 2, w)
    if full_range:
        cv2.LUT(yuv[:h], _LUT_Y, dst=yuv[:h])
        cv2.LUT(yuv[h:], _LUT_C, dst=yuv[h:])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)


@dataclass
class Frame:
    image: np.ndarray  # HxWx3, BGR
    ts: float  # unix vaqt (soniya)
    index: int  # shu manba ichidagi tartib raqami
    source: str = ""


@dataclass
class SourceStats:
    connected: bool = False
    frames: int = 0
    reconnects: int = 0
    last_frame_at: float | None = None
    last_error: str | None = None
    fps: float = 0.0
    info: StreamInfo | None = None
    _fps_window: list[float] = field(default_factory=list, repr=False)


def _parse_rate(rate: str) -> float:
    if "/" in rate:
        n, d = rate.split("/")
        return float(n) / float(d) if float(d) else 0.0
    return float(rate or 0)


def probe(cfg: SourceConfig, timeout: float = 15.0) -> StreamInfo:
    """ffprobe orqali o'lcham, kadr tezligi va kodekni aniqlaydi."""
    cmd = ["ffprobe", "-v", "error"]
    if cfg.kind is SourceKind.rtsp:
        cmd += ["-rtsp_transport", "tcp"]
    elif cfg.kind is SourceKind.webcam:
        cmd += ["-f", "v4l2"]
    cmd += [
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,pix_fmt,color_range",
        "-of",
        "json",
        cfg.uri,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe xatosi: {redact_text(out.stderr.strip())[-300:]}")
    streams = json.loads(out.stdout).get("streams") or []
    if not streams:
        raise RuntimeError("video oqim topilmadi")
    s = streams[0]
    fps = _parse_rate(s.get("avg_frame_rate", "0")) or _parse_rate(s.get("r_frame_rate", "0"))
    full = str(s.get("pix_fmt", "")).startswith("yuvj") or s.get("color_range") == "pc"
    return StreamInfo(int(s["width"]), int(s["height"]), fps, s.get("codec_name", ""), full)


_HAS_CUDA: bool | None = None


def cuda_available() -> bool:
    global _HAS_CUDA
    if _HAS_CUDA is None:
        try:
            cmd = [ffmpeg_bin(), "-hide_banner", "-hwaccels"]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
            _HAS_CUDA = "cuda" in out.split() and shutil.which("nvidia-smi") is not None
        except (OSError, subprocess.SubprocessError):
            _HAS_CUDA = False
    return _HAS_CUDA


def gpu_path(cfg: SourceConfig, info: StreamInfo) -> bool:
    """Kadr GPU'da kichraytirilib NV12 bo'lib keladimi (aks holda CPU'da, BGR)."""
    w, h = out_size(cfg, info)
    return (cfg.hwaccel and cfg.kind is not SourceKind.webcam and info.codec in GPU_CODECS
            and w % 2 == 0 and h % 2 == 0 and cuda_available())  # fmt: skip


def ffmpeg_command(cfg: SourceConfig, info: StreamInfo, gpu: bool | None = None) -> list[str]:
    if gpu is None:
        gpu = gpu_path(cfg, info)
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin"]
    if gpu:
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    elif cfg.hwaccel and cuda_available() and cfg.kind is not SourceKind.webcam:
        cmd += ["-hwaccel", "cuda"]
    if cfg.kind is SourceKind.rtsp:
        cmd += ["-rtsp_transport", "tcp", "-timeout", "5000000", "-fflags", "nobuffer"]
        cmd += ["-flags", "low_delay"]
    elif cfg.kind is SourceKind.file:
        if cfg.realtime:
            cmd += ["-re"]
        if cfg.loop:
            cmd += ["-stream_loop", "-1"]
    elif cfg.kind is SourceKind.webcam:
        cmd += ["-f", "v4l2"]
    cmd += ["-i", cfg.uri, "-an", "-sn", "-dn"]
    filters = []
    if cfg.fps:
        filters.append(f"fps={cfg.fps}")
    w, h = out_size(cfg, info)
    if gpu:
        filters += [f"scale_cuda={w}:{h}:format=nv12", "hwdownload", "format=nv12"]
    elif (w, h) != (info.width, info.height):
        filters.append(f"scale={w}:{h}")
    if filters:
        cmd += ["-vf", ",".join(filters)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "nv12" if gpu else "bgr24", "pipe:1"]
    return cmd


def out_size(cfg: SourceConfig, info: StreamInfo) -> tuple[int, int]:
    if cfg.width and cfg.height:
        return cfg.width, cfg.height
    if cfg.width:
        return cfg.width, round(info.height * cfg.width / info.width / 2) * 2
    if cfg.height:
        return round(info.width * cfg.height / info.height / 2) * 2, cfg.height
    return info.width, info.height


class VideoSource:
    """Fon oqimida kadrlarni o'qiydigan manba.

    `latest()` eng oxirgi kadrni qaytaradi (tahlil sekinlashsa eski kadrlar to'planmaydi).
    `frames()` har yangi kadrni ketma-ket beradi.
    """

    def __init__(self, cfg: SourceConfig, *, max_backoff: float = 30.0) -> None:
        self.cfg = cfg
        self.name = cfg.name or redact_url(cfg.uri)
        self.stats = SourceStats()
        self._max_backoff = max_backoff
        self._lock = threading.Condition()
        self._frame: Frame | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._gpu_failed_at: float | None = None  # GPU yo'li kadr bermagan vaqt

    # --- boshqaruv --------------------------------------------------------
    def start(self) -> VideoSource:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name=f"src:{self.name}", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._kill()
        if self._thread:
            self._thread.join(timeout=5)
        with self._lock:
            self._lock.notify_all()

    def __enter__(self) -> VideoSource:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # --- o'qish -----------------------------------------------------------
    def latest(self) -> Frame | None:
        with self._lock:
            return self._frame

    def wait(self, after_index: int = -1, timeout: float = 5.0) -> Frame | None:
        """`after_index` dan keyingi kadr kelguncha kutadi."""
        deadline = time.monotonic() + timeout
        with self._lock:
            while not self._stop.is_set():
                f = self._frame
                if f is not None and f.index > after_index:
                    return f
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._lock.wait(left)
        return None

    def frames(self, timeout: float = 10.0):
        idx = -1
        while not self._stop.is_set():
            f = self.wait(idx, timeout)
            if f is None:
                continue
            idx = f.index
            yield f

    # --- ichki ------------------------------------------------------------
    def _kill(self) -> None:
        p = self._proc
        if p and p.poll() is None:
            p.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=3)

    def _run(self) -> None:
        backoff = 1.0
        index = 0
        while not self._stop.is_set():
            try:
                info = self.stats.info or probe(self.cfg)
                self.stats.info = info
                w, h = out_size(self.cfg, info)
                failed = self._gpu_failed_at
                gpu = (failed is None or time.monotonic() - failed > GPU_RETRY_S) and gpu_path(
                    self.cfg, info
                )
                frames = self.stats.frames
                try:
                    index = self._read_loop(info, w, h, index, gpu)
                finally:
                    if gpu and self.stats.frames == frames and not self._stop.is_set():
                        self._gpu_failed_at = time.monotonic()
                        logger.warning("{}: GPU yo'li kadr bermadi, CPU yo'li ishlatiladi",
                                       self.name)  # fmt: skip
                if self.stats.connected:
                    backoff = 1.0
            except Exception as e:  # noqa: BLE001 - manba xatosi qayta ulanishga olib keladi
                if self._stop.is_set():
                    break
                self.stats.last_error = redact_text(str(e))[-300:]
                logger.warning("{}: {}", self.name, self.stats.last_error)
            finally:
                self._kill()
                self.stats.connected = False
            if self._stop.is_set():
                break
            self.stats.reconnects += 1
            logger.info("{}: {:.0f} s dan keyin qayta ulanadi", self.name, backoff)
            self._stop.wait(backoff)
            backoff = min(backoff * 2, self._max_backoff)
            # Kamera sozlamasi o'zgargan bo'lishi mumkin: keyingi ulanishda qayta aniqlanadi
            self.stats.info = None

    def _read_loop(self, info: StreamInfo, w: int, h: int, index: int, gpu: bool = False) -> int:
        size = w * h * 3 // 2 if gpu else w * h * 3
        cmd = ffmpeg_command(self.cfg, info, gpu)
        logger.debug("{}: {}", self.name, " ".join(redact_url(c) for c in cmd))
        proc = self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=size
        )
        assert proc.stdout is not None
        stdout = proc.stdout
        # stderr fonda o'qiladi: aks holda xato xabarlari quvurni to'ldirib FFmpeg'ni to'xtatadi
        err_tail = bytearray()
        drain = threading.Thread(target=_drain, args=(proc.stderr, err_tail),
                                 name=f"err:{self.name}", daemon=True)  # fmt: skip
        drain.start()
        last = [time.monotonic(), False]  # oxirgi kadr vaqti, kadr kelganmi
        stalled = threading.Event()
        done = threading.Event()

        def watchdog() -> None:
            while not done.wait(1.0):
                limit = STALL_S if last[1] else STALL_FIRST_S
                if time.monotonic() - last[0] > limit and proc.poll() is None:
                    stalled.set()
                    with contextlib.suppress(OSError):
                        proc.kill()
                    return

        threading.Thread(target=watchdog, name=f"wd:{self.name}", daemon=True).start()
        try:
            while not self._stop.is_set():
                buf = _read_exact(stdout, size)
                if buf is None:
                    self._kill()
                    drain.join(timeout=2)
                    if stalled.is_set():
                        limit = STALL_S if last[1] else STALL_FIRST_S
                        raise ConnectionError(f"{limit:.0f} s kadr kelmadi, FFmpeg osilib qoldi")
                    msg = redact_text(bytes(err_tail).decode(errors="replace").strip())[-300:]
                    raise ConnectionError(msg or "oqim tugadi")
                last[0], last[1] = time.monotonic(), True
                now = time.time()
                if gpu:
                    img = nv12_to_bgr(buf, w, h, info.full_range)
                else:
                    img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                frame = Frame(img, now, index, self.name)
                index += 1
                st = self.stats
                st.connected = True
                st.frames += 1
                st.last_frame_at = now
                st.last_error = None
                st._fps_window.append(now)
                if len(st._fps_window) > 50:
                    st._fps_window.pop(0)
                if len(st._fps_window) > 1:
                    span = st._fps_window[-1] - st._fps_window[0]
                    st.fps = (len(st._fps_window) - 1) / span if span > 0 else 0.0
                with self._lock:
                    self._frame = frame
                    self._lock.notify_all()
        finally:
            done.set()
        return index


def _drain(stream, tail: bytearray, keep: int = 4096) -> None:
    """Oqimni oxirigacha o'qiydi, oxirgi `keep` baytini `tail`da saqlaydi."""
    if stream is None:
        return
    with contextlib.suppress(OSError, ValueError):
        while chunk := stream.read1(4096):
            tail += chunk
            if len(tail) > keep:
                del tail[:-keep]


def _read_exact(stream, size: int) -> bytearray | None:
    buf = bytearray(size)
    view = memoryview(buf)
    got = 0
    while got < size:
        n = stream.readinto(view[got:])
        if not n:
            return None
        got += n
    return buf
