import shutil
import subprocess
import time

import pytest

from app.capture.source import (
    SourceConfig,
    SourceKind,
    VideoSource,
    build_rtsp_url,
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
