"""HOI-DETR ishchisi: qo'llar va ular ushlab turgan buyumlar (alohida muhit, Python 3.7).

Loyiha kodidan hech narsa import qilmaydi; HOI-DETR papkasidan ishga tushiriladi
(`deploy/hoi_env.sh` buyruqni chiqaradi):
    cd <HOI-DETR> && PYTHONPATH=.:demo python <kassa-v3>/app/hoi/worker.py <DATA_DIR>/hoi
So'rovlar `in/<hodisa>.json`, javoblar `out/<hodisa>.json` (`app/desk/hoi.py`).
"""

import json
import os
import sys
import time

CONFIG = "projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_with_relation_only_all_losses_custom.py"  # noqa: E501
CHECKPOINT = "checkpoints/epoch_5.pth"
SCORE = 0.3
NMS_IOU = 0.5
IDLE_S = 1.0


class Model:
    def __init__(self):  # pragma: no cover - alohida muhit va GPU talab qiladi
        from configs import CLASS_NAMES
        from helpers import call_interaction, find_interaction_branch, run_inference
        from mmdet.apis import init_detector
        from mmdet.datasets.pipelines import Compose
        from projects import configs as _configs  # noqa: F401 - modullarni ro'yxatga oladi

        self.names = CLASS_NAMES
        self.call, self.infer = call_interaction, run_inference
        self.model = init_detector(CONFIG, CHECKPOINT, device="cuda:0")
        self.model.eval()
        self.pipeline = Compose(self.model.cfg.data.test.pipeline)
        self.branch = find_interaction_branch(self.model.query_head)
        self.name = os.path.basename(CHECKPOINT)

    def __call__(self, path):  # pragma: no cover
        dets, emb = self.infer(
            self.model, self.pipeline, path, device="cuda:0", class_names=self.names,
            score_thr=SCORE, nms_iou=NMS_IOU)  # fmt: skip
        hands = [d for d in dets if d["class_id"] == 0]
        objects = [d for d in dets if d["class_id"] == 1]
        out = []
        for h in hands:
            best = 0.0
            for o in objects:
                held, prob = self.call(self.branch, emb[h["query_idx"]], emb[o["query_idx"]])
                if held:
                    best = max(best, prob * float(o["score"]))
            box = [float(v) for v in h["box"]]
            out.append({"box": box, "score": float(h["score"]), "object": best})
        return out


def image_size(path):  # pragma: no cover
    import cv2

    h, w = cv2.imread(path).shape[:2]
    return [w, h]


def process(request, model, size=image_size):
    """Bitta so'rov -> javob. Kadr o'qilmasa tashlab ketiladi."""
    frames = []
    for f in request.get("frames") or []:
        if not os.path.isfile(f["path"]):
            continue
        frames.append({"camera": f["camera"], "t": f["t"], "people": f.get("people") or [],
                       "size": size(f["path"]), "hands": model(f["path"])})  # fmt: skip
    return {"event_id": request["event_id"], "model": model.name, "frames": frames}


def run_once(root, model, size=image_size):
    """Navbatdagi bitta so'rov; ish bo'lmasa False."""
    inbox, outbox = os.path.join(root, "in"), os.path.join(root, "out")
    names = sorted(n for n in os.listdir(inbox) if n.endswith(".json"))
    if not names:
        return False
    path = os.path.join(inbox, names[0])
    try:
        with open(path, encoding="utf-8") as fh:
            result = process(json.load(fh), model, size)
        tmp = os.path.join(outbox, names[0] + ".part")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(result, fh)
        os.replace(tmp, os.path.join(outbox, names[0]))
    except Exception as e:  # noqa: BLE001 - bitta buzuq so'rov navbatni to'xtatmasin
        print("xato:", names[0], e, flush=True)
    os.remove(path)
    return True


def main():  # pragma: no cover
    root = sys.argv[1]
    for d in ("in", "out"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    model = Model()
    print("HOI-DETR ishchisi tayyor", flush=True)
    while True:
        if not run_once(root, model):
            time.sleep(IDLE_S)


if __name__ == "__main__":
    main()
