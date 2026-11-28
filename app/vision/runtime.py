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


def providers(
    fp16: bool = True,
    cache_dir: str | None = None,
    profile: dict[str, tuple[str, str, str]] | None = None,
    use_trt: bool = True,
) -> list:
    """Ustuvorlik: TensorRT (FP16) -> CUDA -> CPU.

    `profile`: dinamik o'lchamli kirishlar uchun {"input": ("1x3x384x288", opt, max)} - aks holda
    TensorRT har yangi paket o'lchamida engine'ni qayta quradi.
    """
    avail = init_gpu()
    out: list = []
    if use_trt and "TensorrtExecutionProvider" in avail:
        opts: dict[str, object] = {"trt_fp16_enable": fp16}
        if cache_dir:
            opts |= {
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": cache_dir,
                "trt_timing_cache_enable": True,
                "trt_timing_cache_path": cache_dir,
            }
        if profile:
            for key, idx in (("min", 0), ("opt", 1), ("max", 2)):
                opts[f"trt_profile_{key}_shapes"] = ",".join(
                    f"{name}:{shapes[idx]}" for name, shapes in profile.items()
                )
        out.append(("TensorrtExecutionProvider", opts))
    if "CUDAExecutionProvider" in avail:
        out.append("CUDAExecutionProvider")
    out.append("CPUExecutionProvider")
    return out
