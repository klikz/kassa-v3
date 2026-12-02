#!/usr/bin/env bash
# Kassa nazorati: Ubuntu serverga o'rnatish (T7.1). Docker ishlatilmaydi.
# Qayta ishga tushirilsa ham xavfsiz (bor narsalar o'zgarmaydi, yetishmagani qo'shiladi).
#
#   sudo deploy/install.sh                 # loyiha papkasidan, joriy foydalanuvchi nomidan
#   sudo KASSA_USER=kassa deploy/install.sh
#   sudo WEB_HOST=0.0.0.0 deploy/install.sh   # panelga boshqa kompyuterlardan to'g'ridan-to'g'ri
#   sudo HTTPS=1 deploy/install.sh            # Caddy orqali HTTPS (deploy/Caddyfile)
#
# .env ni foydalanuvchi to'ldiradi (DATABASE_URL, REDIS_URL, CAMERA_USER/PASSWORD, DATA_DIR).
# Telegram token panelda kiritiladi.
set -euo pipefail

DIR="$(cd "$(dirname "$0")/.." && pwd)"
KASSA_USER="${KASSA_USER:-${SUDO_USER:-$(id -un)}}"
WEB_HOST="${WEB_HOST:-127.0.0.1}"
HTTPS="${HTTPS:-0}"
SERVICES=(kassa3-web kassa3-vision kassa3-desk kassa3-recorder kassa3-notifier)

log() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31mXATO:\033[0m %s\n' "$*" >&2; exit 1; }
as_user() { sudo -u "$KASSA_USER" -H bash -lc "cd '$DIR' && $*"; }

[[ $EUID -eq 0 ]] || die "sudo bilan ishga tushiring"
id "$KASSA_USER" >/dev/null 2>&1 || die "foydalanuvchi yo'q: $KASSA_USER"
grep -qi ubuntu /etc/os-release || log "Ogohlantirish: Ubuntu emas, davom etilmoqda"

log "Tizim paketlari"
need=()
for p in postgresql redis-server ffmpeg git curl; do
  dpkg -s "$p" >/dev/null 2>&1 || need+=("$p")
done
if ((${#need[@]})); then
  apt-get update -q && apt-get install -y -q "${need[@]}"
fi
systemctl enable --now postgresql redis-server >/dev/null

log "GPU va guruhlar"
command -v nvidia-smi >/dev/null || log "Ogohlantirish: nvidia-smi topilmadi (NVIDIA drayveri kerak)"
for g in video render; do getent group "$g" >/dev/null && usermod -aG "$g" "$KASSA_USER"; done

log ".env"
if [[ ! -f "$DIR/.env" ]]; then
  cp "$DIR/.env.example" "$DIR/.env"
  chown "$KASSA_USER": "$DIR/.env"
  chmod 600 "$DIR/.env"
  die ".env yaratildi: $DIR/.env ni to'ldirib, skriptni qayta ishga tushiring"
fi
chmod 600 "$DIR/.env"

log "Python muhit (uv)"
as_user 'command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh'
as_user 'export PATH="$HOME/.local/bin:$PATH"; uv sync --frozen'

log "Frontend"
as_user 'command -v npm >/dev/null || { echo "npm topilmadi (Node.js 22+ kerak)"; exit 1; }'
as_user 'cd frontend && npm ci --no-audit --no-fund && npm run build'

log "Ma'lumotlar papkasi"
DATA_DIR="$(grep -E '^DATA_DIR=' "$DIR/.env" | cut -d= -f2- || true)"
DATA_DIR="${DATA_DIR:-/var/lib/kassa3}"
mkdir -p "$DATA_DIR"/{recordings,clips,faces,appearance,events,staged,backups,logs,snapshots,plog,desk}
chown -R "$KASSA_USER": "$DATA_DIR"

log "Ma'lumotlar bazasi migratsiyasi"
as_user '.venv/bin/alembic upgrade head'

log "Modellar"
as_user '.venv/bin/python -m tools.prepare_models'
as_user '.venv/bin/python -m tools.check_env' || log "Ogohlantirish: muhit tekshiruvida muammo (yuqoriga qarang)"

log "systemd xizmatlari"
for unit in "$DIR"/deploy/systemd/*.service "$DIR"/deploy/systemd/*.timer; do
  sed -e "s#@USER@#$KASSA_USER#g" -e "s#@DIR@#$DIR#g" -e "s#@WEB_HOST@#$WEB_HOST#g" \
    "$unit" > "/etc/systemd/system/$(basename "$unit")"
done
systemctl daemon-reload
systemctl enable --now "${SERVICES[@]}" kassa3-backup.timer

if [[ "$HTTPS" == "1" ]]; then
  log "HTTPS (Caddy)"
  dpkg -s caddy >/dev/null 2>&1 || apt-get install -y -q caddy
  # kassa-v2 ning Caddy sozlamasi ustidan yozilmaydi
  if [[ -f /etc/caddy/Caddyfile ]] && ! grep -q "127.0.0.1:8801" /etc/caddy/Caddyfile \
     && grep -q reverse_proxy /etc/caddy/Caddyfile; then
    die "/etc/caddy/Caddyfile boshqa dasturniki: deploy/Caddyfile ni qo'lda qo'shing"
  fi
  install -m 644 "$DIR/deploy/Caddyfile" /etc/caddy/Caddyfile
  systemctl reload caddy || systemctl restart caddy
  command -v ufw >/dev/null && ufw allow 443/tcp >/dev/null || true
fi

log "Holat"
for s in "${SERVICES[@]}"; do printf '  %-16s %s\n' "$s" "$(systemctl is-active "$s")"; done
echo
echo "Panel: http://127.0.0.1:8801 (birinchi kirish: admin / admin123, parolni darhol almashtiring)"
