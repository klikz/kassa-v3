"""Model nomzodlarini bir xil oynalarda solishtirish (Ubuntu, GPU).

Oynalar `tools.replay_check` bilan qo'shiladi (`data/replay/`). Har variant butun quvurdan o'tadi:
vision (video) -> perception log -> dvigatel -> kutilgan hodisalar bilan solishtirish.

    uv run python -m tools.compare_models                       # asosiy va barcha mavjud nomzodlar
    uv run python -m tools.compare_models --only asosiy,botsort
    uv run python -m tools.compare_models --detector det_rfdetr_l.onnx

Natija: `docs/qabul/modellar.md` (recall, soxta, trek raqamlari soni, ms, GPU xotirasi). Trek
raqamlari qancha kam bo'lsa (odamlar soni bir xil) kuzatuv shuncha kam uziladi. Model shundan keyin
qo'lda yoqiladi: `tools.models add/activate`, kuzatuvchi `/settings` da.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from app.vision.models import MODELS_DIR
from app.vision.wholebody import MODEL_256, MODEL_384

OUT = Path(__file__).resolve().parents[1] / "docs" / "qabul" / "modellar.md"


def variants(detector: str | None = None) -> dict[str, list[str]]:
    """Nom -> vision parametrlari; fayli yo'q nomzod qo'shilmaydi."""
    out: dict[str, list[str]] = {"asosiy": []}
    if (MODELS_DIR / MODEL_256).is_file():
        out["rtmw_256"] = ["--wholebody", MODEL_256]
    if (MODELS_DIR / MODEL_384).is_file():
        out["rtmw_384"] = ["--wholebody", MODEL_384]
    out["botsort"] = ["--tracker", "botsort"]
    out["mcbyte"] = ["--tracker", "mcbyte"]
    files = [detector] if detector else [p.name for p in sorted(MODELS_DIR.glob("*rfdetr*.onnx"))]
    for f in files:
        out[Path(f).stem] = ["--detector", f]
    return out


def row(name: str, total: dict[str, Any], reports: list[dict[str, Any]]) -> dict[str, Any]:
    s = total["stage2"]
    hand = s["families"]["hand"]
    n = max(len(reports), 1)
    cams = [c for r in reports for c in (r.get("cameras") or {}).values()]
    return {
        "nomi": name, "recall": s["recall"], "precision": s["precision"], "f1": s["f1"],
        "qol_recall": hand["recall"], "soxta": s["false"],
        "treklar": sum(c.get("track_ids", 0) for c in cams),
        "fps": round(sum(c.get("fps", 0) for c in cams) / max(len(cams), 1), 1),
        "det_ms": round(sum(r.get("det_ms", 0) for r in reports) / n, 1),
        "rtmw_ms": round(sum((r.get("plog") or {}).get("ms", 0) for r in reports) / n, 1),
        "gpu_mb": max((r.get("gpu_mb") or 0 for r in reports), default=0),
    }  # fmt: skip


def to_markdown(rows: list[dict[str, Any]], cases: int) -> str:
    head = ["nomi", "recall", "precision", "f1", "qol_recall", "soxta", "treklar", "fps", "det_ms",
            "rtmw_ms", "gpu_mb"]  # fmt: skip
    lines = [f"# Model nomzodlari ({datetime.now():%Y-%m-%d %H:%M}, {cases} oyna)", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]  # fmt: skip
    for r in rows:
        lines.append("| " + " | ".join("—" if r[k] is None else str(r[k]) for k in head) + " |")
    lines += ["", "Asosiydan recall yoki precision past bo'lsa nomzod yoqilmaydi.", ""]
    return "\n".join(lines)


def main() -> None:
    from tools.replay_check import load_cases, measure

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", help="vergul bilan: asosiy,botsort")
    ap.add_argument("--detector", help="bitta detektor fayli")
    ap.add_argument("--case", action="append")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    todo = variants(a.detector)
    if a.only:
        todo = {k: v for k, v in todo.items() if k in a.only.split(",")}
    cases = {k: v for k, v in load_cases().items() if not a.case or k in a.case}
    if not cases:
        raise SystemExit("Oyna yo'q: avval tools.replay_check add-window")
    rows = []
    for name, flags in todo.items():
        print(f"== {name} {' '.join(flags)}", flush=True)
        try:
            total, reports = measure(cases, flags)
        except Exception as e:  # noqa: BLE001 - ishlamagan nomzod qolganini to'xtatmasin
            print(f"   ishlamadi: {e}")
            continue
        rows.append(row(name, total, reports))
        print("  ", rows[-1])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(to_markdown(rows, len(cases)), encoding="utf-8")
    if a.json:
        a.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    print(OUT)


if __name__ == "__main__":
    main()
