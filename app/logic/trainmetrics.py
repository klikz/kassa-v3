"""O'qitilgan modellar ko'rsatkichlari (T5.2-T5.4): faqat numpy, o'qitish muhitida ham,
loyiha testlarida ham ishlatiladi.

- klassifikator: har sinf precision/recall/F1, macro F1, chalkashlik matritsasi;
- detektor: sinf bo'yicha AP (IoU 0.5, VOC uslubida barcha nuqtalar), mAP50 va kichik obyektlar
  (ramka maydoni `small_px`^2 dan kichik) bo'yicha mAP50;
- re-ID: Rank-1, mAP va to'g'ri bog'lanish ulushi (chegara bilan: chegaradan past bo'lsa
  bog'lanmaydi, bu ham xato hisoblanadi).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def classification_report(y_true, y_pred, classes: list[str]) -> dict[str, Any]:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    n = len(classes)
    cm = np.zeros((n, n), int)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[t, p] += 1
    per = {}
    f1s = []
    for i, c in enumerate(classes):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i].sum() if cm[i].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                  "f1": round(float(f1), 4), "support": int(cm[i].sum())}  # fmt: skip
        if cm[i].sum():
            f1s.append(f1)
    return {
        "per_class": per,
        "macro_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
        "accuracy": round(float((y_true == y_pred).mean()), 4) if len(y_true) else 0.0,
        "confusion": cm.tolist(),
        "classes": classes,
    }


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (N, 4), b (M, 4) x1y1x2y2 -> (N, M)."""
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def _ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def detection_ap(
    preds: list[np.ndarray],
    gts: list[np.ndarray],
    n_classes: int,
    iou_thr: float = 0.5,
    small_px: float | None = 32.0,
) -> dict[str, Any]:
    """preds[i]: (K, 6) x1 y1 x2 y2 ball sinf; gts[i]: (G, 5) x1 y1 x2 y2 sinf (piksel)."""

    def run(only_small: bool) -> list[float | None]:
        aps: list[float | None] = []
        for c in range(n_classes):
            scores, tps, n_gt = [], [], 0
            for p, g in zip(preds, gts, strict=True):
                g = np.asarray(g, np.float64).reshape(-1, 5)
                g = g[g[:, 4] == c]
                p = np.asarray(p, np.float64).reshape(-1, 6)
                p = p[p[:, 5] == c]
                area = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
                small = area < (small_px or 0) ** 2
                count = small if only_small else np.ones(len(g), bool)
                n_gt += int(count.sum())
                used = np.zeros(len(g), bool)
                ious = iou(p[:, :4], g[:, :4]) if len(g) else np.zeros((len(p), 0))
                for k in np.argsort(-p[:, 4]):
                    j = int(np.argmax(ious[k])) if len(g) else -1
                    hit = j >= 0 and ious[k, j] >= iou_thr and not used[j]
                    if hit:
                        used[j] = True
                    if only_small:
                        # kichik obyektlar: katta ramkaga mos bashorat hisobga olinmaydi
                        if j >= 0 and ious[k, j] >= iou_thr and not small[j]:
                            continue
                        box_area = (p[k, 2] - p[k, 0]) * (p[k, 3] - p[k, 1])
                        if not hit and box_area >= (small_px or 0) ** 2:
                            continue
                    scores.append(p[k, 4])
                    tps.append(1.0 if hit else 0.0)
            if n_gt == 0:
                aps.append(None)
                continue
            order = np.argsort(-np.asarray(scores))
            tp = np.asarray(tps)[order] if tps else np.zeros(0)
            ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
            rec = ctp / n_gt
            prec = ctp / np.maximum(ctp + cfp, 1e-9)
            aps.append(_ap(rec, prec) if len(tp) else 0.0)
        return aps

    aps = run(False)
    valid = [a for a in aps if a is not None]
    res: dict[str, Any] = {"ap50": [None if a is None else round(a, 4) for a in aps],
                           "map50": round(float(np.mean(valid)), 4) if valid else 0.0}  # fmt: skip
    if small_px:
        sm = [a for a in run(True) if a is not None]
        res["map50_small"] = round(float(np.mean(sm)), 4) if sm else None
    return res


def reid_metrics(q: np.ndarray, q_ids, g: np.ndarray, g_ids, link_thr: float | None = None
                 ) -> dict[str, Any]:  # fmt: skip
    """q, g: L2 normallangan vektorlar; ids: odam (sessiya) raqamlari.

    Rank-1 va mAP galereyada jufti bor so'rovlar bo'yicha. Bog'lanish ulushi (`link_acc`)
    barcha so'rovlar bo'yicha to'g'ri qarorlar: jufti bor bo'lsa eng yaqini to'g'ri va
    o'xshashlik chegaradan yuqori; jufti yo'q bo'lsa (masalan kassaga kelmagan odam) eng yaqini
    ham chegaradan past (bog'lanmagan).
    """
    q, g = np.asarray(q, np.float32), np.asarray(g, np.float32)
    q_ids, g_ids = np.asarray(q_ids), np.asarray(g_ids)
    sim = q @ g.T if len(g) else np.zeros((len(q), 0), np.float32)
    r1, aps, links, n = 0, [], 0, 0
    thr = -np.inf if link_thr is None else link_thr
    for i in range(len(q)):
        match = g_ids == q_ids[i]
        top = int(np.argmax(sim[i])) if len(g) else -1
        linked = top >= 0 and sim[i, top] >= thr
        if not match.any():
            links += int(not linked)
            continue
        n += 1
        order = np.argsort(-sim[i])
        hits = match[order]
        r1 += int(hits[0])
        prec = np.cumsum(hits) / (np.arange(len(hits)) + 1)
        aps.append(float((prec * hits).sum() / hits.sum()))
        links += int(linked and hits[0])
    return {"queries": n, "distractors": len(q) - n,
            "rank1": round(r1 / n, 4) if n else 0.0,
            "map": round(float(np.mean(aps)), 4) if aps else 0.0,
            "link_acc": round(links / len(q), 4) if len(q) else 0.0}  # fmt: skip


def best_link_threshold(q, q_ids, g, g_ids) -> tuple[float, float]:
    """Bog'lanish ulushi eng yuqori bo'lgan chegara (val to'plamida tanlanadi). Nomzodlar:
    so'rovlarning eng yaqin o'xshashliklari oralig'i."""
    q, g = np.asarray(q, np.float32), np.asarray(g, np.float32)
    if not len(q) or not len(g):
        return 0.0, 0.0
    top = (q @ g.T).max(1)
    cands = np.unique(np.concatenate([[top.min() - 1e-3], np.quantile(top, np.linspace(0, 1, 41))]))
    best = (0.0, -1.0)
    for thr in cands:
        acc = reid_metrics(q, q_ids, g, g_ids, float(thr))["link_acc"]
        if acc > best[1]:
            best = (round(float(thr), 4), acc)
    return best
