#!/usr/bin/env bash
# Ma'lumotlar bazasi va yuz rasmlari zaxirasi (T7.3). systemd timer har kuni chaqiradi.
#   KEEP_DAYS=14 deploy/backup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# .env dan faqat muhitda berilmaganlari olinadi
if [[ -f .env ]]; then
  while IFS='=' read -r k v; do
    [[ -z "${!k:-}" ]] && export "$k=${v%\"}" && export "$k=${!k#\"}"
  done < <(grep -E '^(DATABASE_URL|DATA_DIR)=' .env)
fi
: "${DATABASE_URL:?DATABASE_URL berilmagan}"
DATA_DIR="${DATA_DIR:-/var/lib/kassa3}"
KEEP_DAYS="${KEEP_DAYS:-14}"
DEST="${BACKUP_DIR:-$DATA_DIR/backups}"
mkdir -p "$DEST"
# SQLAlchemy manzili -> libpq manzili
PGURL="${DATABASE_URL/postgresql+psycopg:/postgresql:}"
STAMP="$(date +%Y%m%d-%H%M%S)"
pg_dump --format=custom --no-owner --file "$DEST/kassa-$STAMP.dump.part" "$PGURL"
mv "$DEST/kassa-$STAMP.dump.part" "$DEST/kassa-$STAMP.dump"
# yuz rasmlari kichik va qayta tiklab bo'lmaydi (vektorlar bazada)
if [[ -d "$DATA_DIR/faces" ]]; then
  tar -C "$DATA_DIR" -czf "$DEST/faces-$STAMP.tar.gz" faces
fi
find "$DEST" -maxdepth 1 -type f \( -name 'kassa-*.dump' -o -name 'faces-*.tar.gz' \) \
  -mtime +"$KEEP_DAYS" -delete
echo "zaxira: $DEST/kassa-$STAMP.dump"
