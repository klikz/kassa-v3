"""Model vaznlarini yuklab olish va tayyorlash: `uv run python -m tools.prepare_models`.

Hammasi ruxsat beruvchi litsenziyali (Apache-2.0; re-ID: OpenCV Zoo, Tencent Youtu).
Yuklangan fayllar sha256 bilan tekshiriladi.
YOLOX eksporti NMS bilan keladi; TensorRT undagi TopK ni qura olmaydi (K > 3840), shuning uchun
graf NMS dan oldin kesiladi: chiqish `boxes` (1, 8400, 4) va `scores` (1, 8400) - odam sinfi.
NMS `app/vision/models.py` da bajariladi.
"""

from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MM = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk"
RTMW = "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk"
ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"

# nom: (manba, sha256 (yuklangan fayl), zip ichidagi fayl yoki None)
SOURCES = {
    "det_yolox_x_humanart_e2e.onnx": (
        f"{MM}/yolox_x_8xb8-300e_humanart-a39d44ed.zip",
        "1c6fccc5cd450eb5",
        "end2end.onnx",
    ),
    "pose_rtmpose_x_body7_384x288.onnx": (
        f"{MM}/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip",
        "1174dd5ccf780501",
        "end2end.onnx",
    ),
    # barmoq nuqtalari: asosiy 384x288, zaxira 256x192 (sha256 hali qotirilmagan: birinchi
    # yuklashda chiqarilgan qiymatni shu yerga yozing)
    "wholebody_rtmw_l_384x288.onnx": (
        f"{RTMW}/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip",
        "",
        "end2end.onnx",
    ),
    "wholebody_rtmw_l_256x192.onnx": (
        f"{RTMW}/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip",
        "",
        "end2end.onnx",
    ),
    "face_yunet_2023mar.onnx": (
        f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4",
        None,
    ),
    "face_sface_2021dec.onnx": (
        f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c",
        None,
    ),
    "face_auraface_v1.onnx": (
        "https://huggingface.co/fal/AuraFace-v1/resolve/"
        "af6d057c9b0ec4071d4c49c80e3539258798b609/glintr100.onnx",
        "a7933ea5330113b0",
        None,
    ),
    "reid_youtu_2021nov.onnx": (
        f"{ZOO}/person_reid_youtureid/person_reid_youtu_2021nov.onnx",
        "0579683334d4b944",
        None,
    ),
}


def fetch(name: str) -> None:
    url, sha_prefix, member = SOURCES[name]
    print(f"yuklanmoqda: {url}")
    data = urllib.request.urlopen(url, timeout=120).read()  # noqa: S310 - doimiy manzillar
    digest = hashlib.sha256(data).hexdigest()
    if not sha_prefix:
        print(f"{name}: sha256 {digest[:16]} (SOURCES ga yozib qo'ying)")
    if not digest.startswith(sha_prefix):
        sys.exit(f"{name}: sha256 mos emas ({digest[:16]} != {sha_prefix})")
    if member:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            (path,) = [n for n in z.namelist() if n == member or n.endswith("/" + member)]
            data = z.read(path)
    (MODELS / name).write_bytes(data)


def cut_yolox(src: Path, dst: Path) -> None:
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper, shape_inference
    from onnx.utils import Extractor

    model = shape_inference.infer_shapes(onnx.load(str(src)))
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    nms = next(n for n in g.node if n.op_type == "NonMaxSuppression")
    boxes = prod[nms.input[0]].input[0]  # Gather(boxes, topk_idx) -> (1, 8400, 4)
    topk = next(n for n in g.node if n.op_type == "TopK")
    scores = prod[prod[topk.input[0]].input[0]].input[0]  # Squeeze(ReduceMax(cls*obj))
    sub = Extractor(model).extract_model(["input"], [boxes, scores])
    sg = sub.graph
    # Faqat 0-sinf (odam): scores[:, :, 0]
    sg.initializer.append(numpy_helper.from_array(np.array(0), "cls0"))
    sg.node.append(helper.make_node("Gather", [scores, "cls0"], ["scores"], axis=2))
    sg.node.append(helper.make_node("Identity", [boxes], ["boxes"]))
    del sg.output[:]
    sg.output.extend(
        [
            helper.make_tensor_value_info("boxes", onnx.TensorProto.FLOAT, [1, None, 4]),
            helper.make_tensor_value_info("scores", onnx.TensorProto.FLOAT, [1, None]),
        ]
    )
    onnx.checker.check_model(sub)
    onnx.save(sub, str(dst))
    print(f"tayyor: {dst.name}")


def dynamic_batch(src: Path, dst: Path) -> None:
    """Kesilgan YOLOX grafida paket o'lchamini dinamik qilish: Reshape shakllaridagi qotirilgan
    1 (paket) -> 0 (kirishdan olish). Bir nechta kamera kadri bitta chaqiriqda (T7.6)."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(src))
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    consts = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
    for n in g.node:
        if n.op_type != "Reshape":
            continue
        name = n.input[1]
        if name in inits:
            a = numpy_helper.to_array(inits[name]).copy()
            if a.size and a[0] == 1:
                a[0] = 0
                inits[name].CopyFrom(numpy_helper.from_array(a, name))
        elif name in consts:
            a = numpy_helper.to_array(consts[name].attribute[0].t).copy()
            if a.size and a[0] == 1:
                a[0] = 0
                consts[name].attribute[0].t.CopyFrom(numpy_helper.from_array(a))
    for t in (g.input[0], *g.output):
        t.type.tensor_type.shape.dim[0].dim_param = "N"
    del g.value_info[:]
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
    print(f"tayyor: {dst.name}")


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    for name in SOURCES:
        if not (MODELS / name).is_file():
            fetch(name)
    det = MODELS / "det_yolox_x_humanart.onnx"
    if not det.is_file():
        cut_yolox(MODELS / "det_yolox_x_humanart_e2e.onnx", det)
    dyn = MODELS / "det_yolox_x_humanart_dyn.onnx"
    if not dyn.is_file():
        dynamic_batch(det, dyn)
    print("modellar tayyor:", ", ".join(sorted(p.name for p in MODELS.glob("*.onnx"))))


if __name__ == "__main__":
    main()
