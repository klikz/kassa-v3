#!/usr/bin/env bash
# RF-DETR-L (odam detektori nomzodi, Apache-2.0) ni ONNX ga eksport qilish. Ixtiyoriy.
#   deploy/rfdetr_env.sh           # models/det_rfdetr_l.onnx
# XL va 2XL o'lchamlari boshqa litsenziyada (PML 1.0): ishlatilmaydi.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV="${RFDETR_ENV:-$HOME/.local/share/kassa3-rfdetr}"
[[ -x "$ENV/bin/python" ]] || uv venv --python 3.12 "$ENV"
uv pip install -q --python "$ENV/bin/python" "rfdetr[onnx]"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
(cd "$OUT" && "$ENV/bin/python" - <<'PY'
from rfdetr import RFDETRLarge

RFDETRLarge().export(format="onnx", output_dir="output")
PY
)
F="$(find "$OUT" -name '*.onnx' | head -1)"
[[ -n "$F" ]] || { echo "XATO: eksport fayli topilmadi"; exit 1; }
cp "$F" "$ROOT/models/det_rfdetr_l.onnx"
echo "Tayyor: models/det_rfdetr_l.onnx"
echo "Solishtirish: uv run python -m tools.compare_models --detector det_rfdetr_l.onnx"
echo "Yoqish:       uv run python -m tools.models add detector models/det_rfdetr_l.onnx && \\"
echo "              uv run python -m tools.models activate detector det_rfdetr_l.onnx"
