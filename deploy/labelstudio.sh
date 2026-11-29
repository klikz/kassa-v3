#!/usr/bin/env bash
# Label Studio'ni loyiha muhitidan alohida o'rnatish va ishga tushirish (T5.1).
# Ma'lumot serverdan chiqmaydi: kliplar mahalliy fayl sifatida beriladi.
#   deploy/labelstudio.sh            # http://127.0.0.1:8080
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR="$(grep -E '^DATA_DIR=' .env | cut -d= -f2- || true)"
DATA_DIR="${DATA_DIR:-/var/lib/kassa}"
ENV_DIR="${LABEL_ENV:-$HOME/.local/share/kassa-labelstudio}"
if [[ ! -x "$ENV_DIR/bin/label-studio" ]]; then
  uv venv --python 3.12 "$ENV_DIR"
  uv pip install --python "$ENV_DIR/bin/python" label-studio
fi
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$DATA_DIR"
export LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK=true
exec "$ENV_DIR/bin/label-studio" start --host 127.0.0.1 --port 8080 \
  --data-dir "$DATA_DIR/labeling/labelstudio"
