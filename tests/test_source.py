import shutil
import subprocess
import time

import pytest

from app.capture.source import (
    SourceConfig,
    SourceKind,
    VideoSource,
    build_rtsp_url,
    cuda_available,
    ffmpeg_command,
    nv12_to_bgr,
    probe,
    redact_url,
)

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg yo'q")


def test_build_rtsp_url_hikvision():
    assert build_rtsp_url("192.168.0.21") == "rtsp://192.168.0.21:554/Streaming/Channels/101"
    assert (
        build_rtsp_url("192.168.0.24", channel=2, sub=True, user="u", password="p@ss")
        == "rtsp://u:p%40ss@192.168.0.24:554/Streaming/Channels/202"
    )
    assert build_rtsp_url("10.0.0.5", path="live/main", port=8554).endswith(":8554/live/main")


def test_redact_url():
    assert redact_url("rtsp://u:secret@1.2.3.4/x") == "rtsp://u:***@1.2.3.4/x"
    assert redact_url("/tmp/a.mp4") == "/tmp/a.mp4"


@pytest.fixture(scope="module")
def sample_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("v") / "sample.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=1",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )  # fmt: skip
    return path


@needs_ffmpeg
def test_probe_file(sample_video):
    info = probe(SourceConfig(SourceKind.file, str(sample_video)))
    assert (info.width, info.height) == (320, 240)
    assert info.fps == pytest.approx(25)


@needs_ffmpeg
def test_file_frames_and_resize(sample_video):
    cfg = SourceConfig(SourceKind.file, str(sample_video), width=160, realtime=False)
    with VideoSource(cfg) as src:
        frames = []
        for f in src.frames(timeout=10):
            frames.append(f)
            if len(frames) == 30:  # 25 kadrli fayl: loop ishlashi kerak
                break
    assert frames[0].image.shape == (120, 160, 3)
    assert [f.index for f in frames] == sorted(f.index for f in frames)


@needs_ffmpeg
def test_reconnects_when_stream_ends(sample_video):
    cfg = SourceConfig(SourceKind.file, str(sample_video), realtime=False, loop=False)
    src = VideoSource(cfg, max_backoff=0.2).start()
    try:
        deadline = time.time() + 15
        while src.stats.reconnects < 2 and time.time() < deadline:
            time.sleep(0.05)
        assert src.stats.reconnects >= 2
        assert src.stats.frames > 25  # qayta ulangandan keyin ham kadr o'qildi
    finally:
        src.stop()


@needs_ffmpeg
def test_missing_file_retries_without_crash(tmp_path):
    src = VideoSource(SourceConfig(SourceKind.file, str(tmp_path / "yoq.mp4")), max_backoff=0.1)
    src.start()
    time.sleep(1.0)
    assert src.stats.reconnects >= 1
    assert src.stats.last_error
    assert src.latest() is None
    src.stop()


def test_with_credentials():
    from app.capture.source import with_credentials

    assert with_credentials("rtsp://1.2.3.4/a", "u", "p:1") == "rtsp://u:p%3A1@1.2.3.4/a"
    assert with_credentials("rtsp://x:y@1.2.3.4/a", "u", "p") == "rtsp://x:y@1.2.3.4/a"


def test_redact_text_hides_passwords_in_ffmpeg_errors():
    from app.capture.source import redact_text

    msg = ("rtsp://admin:S3cr:et@192.168.0.24:554/Streaming/Channels/101: Server returned 4XX\n"
           "http://u:p@h/x and rtsp://onlyhost/path")  # fmt: skip
    out = redact_text(msg)
    assert "S3cr" not in out and ":et@" not in out and "u:p@" not in out
    assert "rtsp://admin:***@192.168.0.24:554" in out and "http://u:***@h/x" in out
    assert "rtsp://onlyhost/path" in out


def test_nv12_full_range_matches_ffmpeg_colors():
    """To'liq diapazonli kamera kadri: OpenCV aylantirishi ffmpeg (swscale) bilan bir xil rang."""
    import numpy as np

    w, h = 64, 32
    buf = bytearray(np.full(w * h * 3 // 2, 128, np.uint8).tobytes())
    buf[: w * h] = bytes([255]) * (w * h)  # to'liq oq (Y=255 to'liq diapazonda)
    white = nv12_to_bgr(bytearray(buf), w, h, full_range=True)
    assert white.shape == (h, w, 3) and white.min() >= 250
    clipped = nv12_to_bgr(bytearray(buf), w, h, full_range=False)
    assert clipped.min() >= 250  # cheklangan diapazonda ham oq, lekin kulrang tonlar siljiydi
    buf[: w * h] = bytes([128]) * (w * h)
    gray = nv12_to_bgr(bytearray(buf), w, h, full_range=True)
    assert abs(int(gray.mean()) - 128) <= 2


def test_gpu_command_scales_on_gpu():
    from app.capture.source import StreamInfo

    info = StreamInfo(3840, 2160, 20, "hevc", True)
    cfg = SourceConfig(SourceKind.rtsp, "rtsp://x/y", width=2560)
    cmd = " ".join(ffmpeg_command(cfg, info, gpu=True))
    assert "-hwaccel_output_format cuda" in cmd and "scale_cuda=2560:1440:format=nv12" in cmd
    assert cmd.endswith("-pix_fmt nv12 pipe:1")
    assert "scale=2560:1440" in " ".join(ffmpeg_command(cfg, info, gpu=False))


@needs_ffmpeg
@pytest.mark.skipif(not shutil.which("nvidia-smi"), reason="GPU yo'q")
def test_gpu_path_gives_same_picture_as_cpu(tmp_path):
    import numpy as np

    if not cuda_available():
        pytest.skip("CUDA yo'q")
    path = tmp_path / "full.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360:rate=10:duration=1", "-c:v", "libx264",
                    "-pix_fmt", "yuvj420p", str(path)], check=True)  # fmt: skip
    got = {}
    for gpu in (True, False):
        cfg = SourceConfig(SourceKind.file, str(path), width=320, realtime=False, loop=False)
        src = VideoSource(cfg)
        info = probe(cfg)
        assert info.full_range
        read = src._read_loop
        src._read_loop = lambda i, w, h, n, g=False, f=read, gpu=gpu: f(i, w, h, n, gpu)
        with src:
            got[gpu] = next(src.frames(timeout=10)).image.astype(int)
    assert got[True].shape == got[False].shape == (180, 320, 3)
    assert np.abs(got[True] - got[False]).mean() < 4


def test_hung_ffmpeg_is_killed_and_reconnects(monkeypatch):
    """FFmpeg tirik, lekin kadr bermasa (2026-12-06) nazoratchi uni o'ldirib qayta ulaydi."""
    import sys

    from app.capture import source as s

    w, h = 4, 2
    # 2 ta kadr beradi, keyin stderr'ga ko'p yozib (quvur to'lmasligi kerak) abadiy osiladi
    script = (
        f"import sys,time; sys.stdout.buffer.write(bytes({w * h * 3 * 2})); sys.stdout.flush();"
        "sys.stderr.write('x'*200000); sys.stderr.flush(); time.sleep(600)"
    )
    monkeypatch.setattr(s, "probe", lambda cfg: s.StreamInfo(w, h, 25.0, "rawvideo"))
    cmd = [sys.executable, "-c", script]
    monkeypatch.setattr(s, "ffmpeg_command", lambda cfg, info, gpu=False: cmd)
    monkeypatch.setattr(s, "STALL_S", 0.5)
    monkeypatch.setattr(s, "STALL_FIRST_S", 3.0)
    src = VideoSource(SourceConfig(SourceKind.rtsp, "rtsp://x", hwaccel=False), max_backoff=0.1)
    src.start()
    try:
        deadline = time.time() + 15
        while src.stats.reconnects < 2 and time.time() < deadline:
            time.sleep(0.05)
        assert src.stats.reconnects >= 2
        assert src.stats.frames >= 4  # har ulanishda kadr o'qildi
        assert "kadr kelmadi" in (src.stats.last_error or "")
    finally:
        src.stop()
