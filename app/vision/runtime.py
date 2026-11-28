"""ONNX Runtime GPU muhitini tayyorlash.

pip orqali o'rnatilgan CUDA/cuDNN (`onnxruntime-gpu[cuda,cudnn]`) va TensorRT 10 (`tensorrt-cu13`)
kutubxonalari tizim yo'lida emas: sessiya yaratishdan oldin ularni xotiraga yuklash kerak.
Eslatma: onnxruntime-gpu 1.32 TensorRT 10 bilan yig'ilgan, 11-versiya mos emas.
"""

from __future__ import annotations

import contextlib
from functools import lru_cache


@lru_cache
def init_gpu() -> list[str]:
    """CUDA, cuDNN va TensorRT kutubxonalarini yuklaydi, mavjud bajaruvchilarni qaytaradi."""
    import onnxruntime as ort

    # libnvinfer/libnvonnxparser ni yuklaydi
    with contextlib.suppress(ImportError):
        import tensorrt  # noqa: F401
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    return ort.get_available_providers()


def providers(fp16: bool = True, cache_dir: str | None = None) -> list:
    """Ustuvorlik: TensorRT (FP16) -> CUDA -> CPU."""
    avail = init_gpu()
    out: list = []
    if "TensorrtExecutionProvider" in avail:
        opts: dict[str, object] = {"trt_fp16_enable": fp16}
        if cache_dir:
            opts |= {"trt_engine_cache_enable": True, "trt_engine_cache_path": cache_dir}
        out.append(("TensorrtExecutionProvider", opts))
    if "CUDAExecutionProvider" in avail:
        out.append("CUDAExecutionProvider")
    out.append("CPUExecutionProvider")
    return out
