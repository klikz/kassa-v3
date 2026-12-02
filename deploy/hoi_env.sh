#!/usr/bin/env bash
# HOI-DETR (qo'ldagi buyum, soya rejimi) uchun alohida muhit. Ixtiyoriy.
#   deploy/hoi_env.sh [papka]      # standart: ~/.local/share/kassa3-hoi
# HOI-DETR: https://github.com/AhmadDarKhalil/HOI-DETR (MIT). Vaznlar Hands23 da o'qitilgan:
# ishlatishdan oldin vazn va ma'lumot to'plami shartlarini o'qing.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="${1:-$HOME/.local/share/kassa3-hoi}"
COMMIT=1b367292f3833afd64a204bd4d9d84519541d035
command -v conda >/dev/null || { echo "XATO: conda (miniconda) kerak: Python 3.7 shu orqali"; exit 1; }
mkdir -p "$DIR"
if [[ ! -d "$DIR/HOI-DETR" ]]; then
  git clone https://github.com/AhmadDarKhalil/HOI-DETR.git "$DIR/HOI-DETR"
  git -C "$DIR/HOI-DETR" checkout -q "$COMMIT"
fi
ENV="$DIR/env"
[[ -x "$ENV/bin/python" ]] || conda create -y -p "$ENV" python=3.7
"$ENV/bin/pip" install torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
"$ENV/bin/pip" install mmcv-full==1.5.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html
(cd "$DIR/HOI-DETR" && "$ENV/bin/pip" install -e .)
"$ENV/bin/pip" install timm==0.6.13 fairscale==0.4.6 scipy==1.7.3 yapf==0.40.1 opencv-python \
  numpy==1.21.6 pycocotools tqdm
mkdir -p "$DIR/HOI-DETR/checkpoints"
CKPT="$DIR/HOI-DETR/checkpoints/epoch_5.pth"
if [[ ! -f "$CKPT" ]]; then
  echo "Vaznni yuklang (shartlarini o'qib):"
  echo "  curl -L -o $CKPT https://huggingface.co/ahmaddarkhalil/hoi-detr/resolve/main/epoch_5.pth"
fi
DATA="$(grep -E '^DATA_DIR=' "$ROOT/.env" 2>/dev/null | cut -d= -f2- || true)"
DATA="${DATA:-/var/lib/kassa3}"
echo "Ishga tushirish:"
echo "  cd $DIR/HOI-DETR && PYTHONPATH=.:demo $ENV/bin/python $ROOT/app/hoi/worker.py $DATA/hoi"
