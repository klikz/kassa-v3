#!/usr/bin/env bash
# Zaxiradan tiklash (T7.3). Diqqat: maqsad bazadagi ma'lumotlar zaxira bilan almashtiriladi.
#   deploy/restore.sh /var/lib/kassa3/backups/kassa-20261130-030000.dump [faces-...tar.gz]
# Avval xizmatlarni to'xtating: sudo systemctl stop kassa3-web kassa3-vision kassa3-desk kassa3-notifier
set -euo pipefail
cd "$(dirname "$0")/.."
DUMP="${1:?zaxira fayli kerak}"
# .env dan faqat muhitda berilmaganlari olinadi
if [[ -f .env ]]; then
  while IFS='=' read -r k v; do
    [[ -z "${!k:-}" ]] && export "$k=${v%\"}" && export "$k=${!k#\"}"
  done < <(grep -E '^(DATABASE_URL|DATA_DIR)=' .env)
fi
: "${DATABASE_URL:?DATABASE_URL berilmagan}"
PGURL="${RESTORE_DATABASE_URL:-${DATABASE_URL/postgresql+psycopg:/postgresql:}}"
pg_restore --clean --if-exists --no-owner --dbname "$PGURL" "$DUMP"
if [[ -n "${2:-}" ]]; then
  tar -C "${DATA_DIR:-/var/lib/kassa3}" -xzf "$2"
fi
echo "tiklandi: $DUMP"
