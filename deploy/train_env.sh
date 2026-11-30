#!/usr/bin/env bash
# O'qitish muhiti (T5.2-T5.4): loyiha muhitidan alohida, torch bilan.
# Loyiha kutubxonalari (numpy, opencv, onnx, onnxruntime, sqlalchemy...) .pth orqali ulanadi,
# shuning uchun faqat torch o'rnatiladi. Keshda bo'lsa internetsiz (--offline) o'rnatiladi.
#   deploy/train_env.sh
#   ~/.local/share/kassa-train/bin/python -m train.hand_action --synthetic 300 --epochs 3
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_DIR="${TRAIN_ENV:-$HOME/.local/share/kassa-train}"
TORCH="${TORCH_VERSION:-torch==2.15.0}"
[[ -x .venv/bin/python ]] || { echo "Avval loyiha muhiti: uv sync"; exit 1; }
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  uv venv --python 3.12 "$ENV_DIR"
fi
if ! "$ENV_DIR/bin/python" -c "import torch" 2>/dev/null; then
  uv pip install --python "$ENV_DIR/bin/python" --offline "$TORCH" \
    || uv pip install --python "$ENV_DIR/bin/python" "$TORCH"
fi
SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
ENV_SITE="$("$ENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$SITE" > "$ENV_SITE/kassa_project.pth"
"$ENV_DIR/bin/python" - <<'PY'
import torch, onnx, onnxruntime, cv2, numpy
print(f"torch {torch.__version__}, CUDA: {torch.cuda.is_available()}, onnx {onnx.__version__}")
PY
echo "Tayyor: $ENV_DIR/bin/python -m train.<skript> (loyiha papkasidan)"
