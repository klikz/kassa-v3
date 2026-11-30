"""O'qitish skriptlari uchun umumiy yordamchilar."""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch


def seed_all(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def data_dir() -> Path:
    from app.config import get_settings

    return get_settings().data_dir


def export_onnx(
    model: torch.nn.Module,
    args: tuple,
    path: Path,
    inputs: list[str],
    outputs: list[str],
    meta: dict[str, str],
    dynamic_batch: bool = True,
) -> Path:
    """ONNX (opset 17, paket o'lchami dinamik) + metadata (sinflar, o'lchamlar)."""
    import onnx

    model = model.eval().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    axes = {n: {0: "n"} for n in inputs + outputs} if dynamic_batch else None
    with torch.no_grad():
        torch.onnx.export(
            model,
            tuple(a.cpu() for a in args),
            str(path),
            input_names=inputs,
            output_names=outputs,
            dynamic_axes=axes,
            opset_version=17,
            dynamo=False,
        )
    m = onnx.load(str(path))
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, str(v)
    onnx.save(m, str(path))
    return path


def check_onnx(
    path: Path, feeds: dict[str, np.ndarray], expected: list[np.ndarray], atol: float = 1e-3
) -> float:
    """ONNX Runtime natijasi torch bilan bir xilmi (eng katta farq)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, feeds)
    diff = max(float(np.abs(g - e).max()) for g, e in zip(got, expected, strict=True))
    if diff > atol:
        raise RuntimeError(f"ONNX natijasi farq qiladi: {diff}")
    return diff


def finish(
    task: str,
    onnx_path: Path,
    metrics: dict[str, Any],
    report: dict[str, Any],
    register: bool,
    note: str,
) -> None:
    """Hisobotni yozish va (so'ralsa) reyestrga qo'shish."""
    rep = onnx_path.with_suffix(".json")
    rep.write_text(
        json.dumps(
            {
                "task": task,
                "file": onnx_path.name,
                "metrics": metrics,
                "created": datetime.now().isoformat(),
                **report,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"\nmodel: {onnx_path}\nhisobot: {rep}\nko'rsatkichlar: {metrics}")
    if register:
        from app.vision import registry

        reg = registry.add(
            task,
            onnx_path,
            {k: float(v) for k, v in metrics.items() if isinstance(v, int | float)},
            note,
        )
        registry.save(reg)
        print(
            f"reyestrga qo'shildi. Faollashtirish: uv run python -m tools.models activate "
            f"{task} {onnx_path.name}"
        )
