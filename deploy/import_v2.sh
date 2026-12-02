#!/usr/bin/env bash
# kassa-v2 dan sozlangan narsalarni olish: kameralar, xona chizmasi, kalibrovka, zonalar, shaxslar
# va yuzlar, ish jadvali, foydalanuvchilar, sozlamalar. kassa-v2 faqat o'qiladi.
# Sessiyalar, hodisalar, Telegram chatlari va bot tokeni olinmaydi (ikki dastur bitta botni
# o'qisa xabarlar yo'qoladi: kassa-v3 ga alohida bot kerak).
#
#   deploy/import_v2.sh /home/ai/Desktop/kassa-v2          # kassa-v2 papkasi (.env shu yerda)
#
# Maqsad baza (.env dagi DATABASE_URL) bo'sh bo'lishi kerak: alembic ishlatilmagan.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC="${1:?kassa-v2 papkasi kerak}"
[[ -f .env ]] || { echo "XATO: .env yo'q"; exit 1; }
[[ -f "$SRC/.env" ]] || { echo "XATO: $SRC/.env yo'q"; exit 1; }
val() { grep -E "^$2=" "$1/.env" | tail -1 | cut -d= -f2- | tr -d '"' || true; }
pg() { local u="${1/postgresql+psycopg:/postgresql:}"; echo "$u"; }
SRC_DB="$(pg "$(val "$SRC" DATABASE_URL)")"
DST_DB="$(pg "$(val . DATABASE_URL)")"
SRC_DATA="$(val "$SRC" DATA_DIR)"; SRC_DATA="${SRC_DATA:-/var/lib/kassa}"
DST_DATA="$(val . DATA_DIR)"; DST_DATA="${DST_DATA:-/var/lib/kassa3}"
# DATA_DIR nisbiy bo'lsa har dastur o'z papkasiga nisbatan
[[ "$SRC_DATA" == /* ]] || SRC_DATA="$(cd "$SRC" && realpath -m "$SRC_DATA")"
[[ "$DST_DATA" == /* ]] || DST_DATA="$(realpath -m "$DST_DATA")"
[[ "$SRC_DB" != "$DST_DB" ]] || { echo "XATO: ikkala .env bitta bazani ko'rsatyapti"; exit 1; }
[[ "$SRC_DATA" != "$DST_DATA" ]] || { echo "XATO: ikkala .env bitta DATA_DIR ni ko'rsatyapti"; exit 1; }
N="$(psql -XAtq "$DST_DB" -c "select count(*) from information_schema.tables where table_schema='public'")"
[[ "$N" == 0 ]] || { echo "XATO: maqsad baza bo'sh emas ($N jadval)"; exit 1; }

echo "Baza ko'chirilmoqda (hodisa va sessiyalarsiz)..."
SKIP=()
for t in events event_reviews sessions session_links tracks appearance_samples label_samples \
         staged_takes audit_log telegram_queue telegram_chats; do
  SKIP+=(--exclude-table-data="$t")
done
DUMP="$(mktemp)"
trap 'rm -f "$DUMP"' EXIT
pg_dump --format=custom --no-owner --no-privileges "${SKIP[@]}" --file "$DUMP" "$SRC_DB"
pg_restore --no-owner --no-privileges --exit-on-error --dbname "$DST_DB" "$DUMP"
psql -Xq -v ON_ERROR_STOP=1 "$DST_DB" -v src="$SRC_DATA" -v dst="$DST_DATA" <<'SQL'
delete from settings where key in ('telegram', 'telegram_poll', 'telegram_feed', 'disk_alert');
update face_embeddings set image_path = :'dst' || substr(image_path, length(:'src') + 1)
 where image_path like :'src' || '/%';
SQL

echo "Yuz rasmlari ko'chirilmoqda..."
mkdir -p "$DST_DATA"
if [[ -d "$SRC_DATA/faces" ]]; then cp -a "$SRC_DATA/faces" "$DST_DATA/"; fi

echo "Migratsiya..."
.venv/bin/alembic upgrade head
psql -XAtq "$DST_DB" -c "select 'kameralar: ' || (select count(*) from cameras) || ', zonalar: ' || (select count(*) from zones) || ', shaxslar: ' || (select count(*) from persons) || ', yuzlar: ' || (select count(*) from face_embeddings)"
echo "Tayyor. Foydalanuvchilar va parollar kassa-v2 dagi kabi. Telegram botini panelda kiriting."
