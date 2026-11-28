"""Muhit tekshiruvi: GPU, ONNX Runtime, FFmpeg (NVDEC), PostgreSQL, Redis, kameralar.

Ishlatish:  uv run python -m tools.check_env [--no-cameras] [--onnx-test]
Har band OK / OGOH / XATO bilan chiqadi. XATO bo'lsa chiqish kodi 1.
"""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

OK, WARN, FAIL = "OK", "OGOH", "XATO"
results: list[tuple[str, str, str]] = []


def check(name: str) -> Callable[[Callable[[], tuple[str, str]]], Callable[[], None]]:
    def deco(fn: Callable[[], tuple[str, str]]) -> Callable[[], None]:
        def run() -> None:
            try:
                status, detail = fn()
            except Exception as e:  # noqa: BLE001 - har qanday xato hisobotga tushadi
                status, detail = FAIL, f"{type(e).__name__}: {e}"
            results.append((status, name, detail))

        return run

    return deco


@check("NVIDIA drayver va GPU")
def nvidia() -> tuple[str, str]:
    if not shutil.which("nvidia-smi"):
        return FAIL, "nvidia-smi topilmadi"
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,temperature.gpu",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return OK, out


@check("ONNX Runtime bajaruvchilari")
def onnx_providers() -> tuple[str, str]:
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    prov = ort.get_available_providers()
    detail = f"v{ort.__version__}: {', '.join(prov)}"
    if "CUDAExecutionProvider" not in prov:
        return FAIL, detail
    if "TensorrtExecutionProvider" not in prov:
        return WARN, detail + " (TensorRT yo'q)"
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        return WARN, detail + " (TensorRT kutubxonalari o'rnatilmagan: tensorrt-cu13)"
    return OK, detail


def _tiny_onnx(path: Path) -> None:
    """Sinov uchun kichik konvolyutsion model yaratadi (onnx paketi orqali)."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = numpy_helper.from_array(np.random.rand(16, 3, 3, 3).astype(np.float32), "w")
    node = helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])
    relu = helper.make_node("Relu", ["y"], ["z"])
    graph = helper.make_graph(
        [node, relu],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 16, 640, 640])],
        [w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, path)


def onnx_run(provider: str) -> Callable[[], None]:
    @check(f"Namunaviy ONNX model: {provider}")
    def run() -> tuple[str, str]:
        import time

        import numpy as np
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.onnx"
            _tiny_onnx(path)
            opts: dict[str, object] = {}
            if provider == "TensorrtExecutionProvider":
                opts = {"trt_fp16_enable": True}
            so = ort.SessionOptions()
            so.log_severity_level = 4
            sess = ort.InferenceSession(str(path), so, providers=[(provider, opts)])
            used = sess.get_providers()[0]
            x = np.random.rand(1, 3, 640, 640).astype(np.float32)
            sess.run(None, {"x": x})
            t = time.perf_counter()
            for _ in range(20):
                sess.run(None, {"x": x})
            ms = (time.perf_counter() - t) / 20 * 1000
        if used != provider:
            return FAIL, f"{used} ishladi"
        return OK, f"{ms:.2f} ms/kadr"

    return run


@check("FFmpeg va NVDEC (cuvid)")
def ffmpeg() -> tuple[str, str]:
    if not shutil.which("ffmpeg"):
        return FAIL, "ffmpeg topilmadi"
    ver = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout
    dec = subprocess.run(
        ["ffmpeg", "-hide_banner", "-decoders"], capture_output=True, text=True
    ).stdout
    has = [c for c in ("h264_cuvid", "hevc_cuvid") if c in dec]
    first = ver.splitlines()[0].split(" Copyright")[0]
    if len(has) < 2:
        return WARN, f"{first}; NVDEC dekoderlari yo'q"
    return OK, f"{first}; {', '.join(has)}"


@check("PostgreSQL")
def postgres() -> tuple[str, str]:
    from sqlalchemy import create_engine, text

    from app.config import get_settings

    eng = create_engine(get_settings().database_url, connect_args={"connect_timeout": 3})
    with eng.connect() as c:
        v = c.execute(text("select version()")).scalar_one()
    return OK, str(v).split(",")[0]


@check("Redis")
def redis_check() -> tuple[str, str]:
    import redis

    from app.config import get_settings

    r = redis.Redis.from_url(get_settings().redis_url, socket_timeout=3)
    r.ping()
    return OK, f"v{r.info('server')['redis_version']}"


def camera(cid: str, host: str) -> Callable[[], None]:
    @check(f"Kamera {cid} ({host})")
    def run() -> tuple[str, str]:
        open_ports = []
        for port in (80, 554, 8000):
            with socket.socket() as s:
                s.settimeout(1.5)
                if s.connect_ex((host, port)) == 0:
                    open_ports.append(port)
        if 554 not in open_ports:
            return FAIL, f"RTSP (554) yopiq; ochiq: {open_ports or 'yo`q'}"
        return OK, f"ochiq portlar: {open_ports}"

    return run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cameras", action="store_true")
    ap.add_argument("--onnx-test", action="store_true", help="CUDA va TensorRT'da model ishlatish")
    args = ap.parse_args()

    checks = [nvidia, onnx_providers, ffmpeg, postgres, redis_check]
    if args.onnx_test:
        checks += [onnx_run("CUDAExecutionProvider"), onnx_run("TensorrtExecutionProvider")]
    if not args.no_cameras:
        from app.config import get_settings

        checks += [camera(c.id, c.host) for c in get_settings().camera_seeds()]
    for c in checks:
        c()

    width = max(len(n) for _, n, _ in results)
    for status, name, detail in results:
        print(f"[{status:>4}] {name:<{width}}  {detail}")
    return 1 if any(s == FAIL for s, _, _ in results) else 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.exit(main())
