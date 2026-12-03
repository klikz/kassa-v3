#!/usr/bin/env bash
# Kassa xizmatlarini ishga tushirish va to'xtatish (systemd'siz, `make start` / `make stop`).
#
#   deploy/run.sh start     # baza va Redis tekshiriladi, migratsiya, frontend build, xizmatlar
#   deploy/run.sh stop      # ishga tushirilgan xizmatlarni to'xtatadi
#   deploy/run.sh status | restart | logs
#
# Xizmatlar: web (backend + frontend, :8801), vision (kameralar tahlili), desk (kassa
# sessiyalari va hodisalari), recorder (sessiyalar videosi), notifier (Telegram). Faqat ba'zilari: SERVICES="web notifier" deploy/run.sh start
# PID va chiqish loglari: .run/<xizmat>.pid|.log (asosiy loglar DATA_DIR/logs da).
# Avval qo'lda ishga tushirilgan xuddi shu jarayon topilsa, qayta ishga tushirilmaydi va
# boshqaruvga olinadi (keyin `stop` uni ham to'xtatadi). systemd xizmati faol bo'lsa tegilmaydi.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
RUN="${RUN_DIR:-$ROOT/.run}"
PY="$ROOT/.venv/bin/python"
ALL="web vision desk recorder notifier"
SERVICES="${SERVICES:-$ALL}"
WEB_HOST="${WEB_HOST:-$(grep -E '^WEB_HOST=' .env 2>/dev/null | cut -d= -f2- || true)}"
WEB_HOST="${WEB_HOST:-127.0.0.1}"
WEB_PORT="${WEB_PORT:-8801}"
mkdir -p "$RUN"

cmd_of() {  # xizmat buyrug'i (sinov uchun CMD_<nom> bilan almashtiriladi)
  local override="CMD_$1"
  if [[ -n "${!override:-}" ]]; then echo "${!override}"; return; fi
  case "$1" in
    web) echo "$ROOT/.venv/bin/uvicorn app.web.main:app --host $WEB_HOST --port $WEB_PORT --proxy-headers" ;;
    vision) echo "$PY -m app.vision.main" ;;
    desk) echo "$PY -m app.desk.main" ;;
    recorder) echo "$PY -m app.capture.recorder" ;;
    notifier) echo "$PY -m app.notify.telegram" ;;
    *) return 1 ;;
  esac
}

pattern_of() {  # qo'lda ishga tushirilganini topish uchun
  local override="CMD_$1"
  if [[ -n "${!override:-}" ]]; then echo "${!override}"; return; fi
  case "$1" in
    web) echo "uvicorn app.web.main:app" ;;
    vision) echo "-m app.vision.main" ;;
    desk) echo "-m app.desk.main" ;;
    recorder) echo "-m app.capture.recorder" ;;
    notifier) echo "-m app.notify.telegram" ;;
  esac
}

# shu papkadan ishlayotgan jarayonmi: kassa-v2 ham xuddi shu nomli modullarni ishlatadi, uning
# jarayonlari boshqaruvga olinmasin va to'xtatilmasin
ours() { [[ "$(readlink -f "/proc/$1/cwd" 2>/dev/null)" == "$ROOT" ]]; }

find_running() {
  local p
  for p in $(pgrep -af -- "$(pattern_of "$1")" | grep -v -e "--files" -e "--duration" \
             | awk -v me=$$ '$1 != me {print $1}'); do
    if ours "$p"; then echo "$p"; return; fi
  done
}

alive() { [[ -n "${1:-}" ]] && kill -0 "$1" 2>/dev/null; }
pid_of() { [[ -f "$RUN/$1.pid" ]] && cat "$RUN/$1.pid"; }
systemd_active() { command -v systemctl >/dev/null && systemctl is-active --quiet "kassa3-$1" 2>/dev/null; }

# `deploy/autostart.sh` o'rnatgan xizmat (sinovda CMD_<nom> berilsa hisobga olinmaydi)
user_unit() {
  local override="CMD_$1"
  [[ -z "${!override:-}" ]] && command -v systemctl >/dev/null \
    && [[ "$(systemctl --user show -p WorkingDirectory --value "kassa3-$1" 2>/dev/null)" == "$ROOT" ]]
}

check_deps() {
  local ok=1
  if ! pg_isready -q -h "${PGHOST:-127.0.0.1}" -p "${PGPORT:-5432}" 2>/dev/null; then
    echo "PostgreSQL ishlamayapti, ishga tushirilmoqda..."
    sudo -n systemctl start postgresql 2>/dev/null || true
    sleep 2
    pg_isready -q -h "${PGHOST:-127.0.0.1}" -p "${PGPORT:-5432}" || { echo "XATO: PostgreSQL ishga tushmadi (sudo systemctl start postgresql)"; ok=0; }
  fi
  if ! "$PY" -c "from app.web.security import get_redis; get_redis().ping()" 2>/dev/null; then
    echo "Redis ishlamayapti, ishga tushirilmoqda..."
    sudo -n systemctl start redis-server 2>/dev/null || true
    sleep 1
    "$PY" -c "from app.web.security import get_redis; get_redis().ping()" 2>/dev/null \
      || { echo "XATO: Redis ishga tushmadi (sudo systemctl start redis-server)"; ok=0; }
  fi
  [[ $ok == 1 ]]
}

build_frontend() {
  [[ -n "${NO_BUILD:-}" ]] && return 0
  local dist=frontend/dist/index.html
  if [[ ! -d frontend/node_modules ]]; then
    echo "Frontend kutubxonalari o'rnatilmoqda (npm ci)..."
    (cd frontend && npm ci --no-audit --no-fund) || return 1
  fi
  if [[ ! -f $dist ]] || [[ -n "$(find frontend/src frontend/index.html frontend/package.json -newer "$dist" -print -quit)" ]]; then
    echo "Frontend yig'ilmoqda..."
    (cd frontend && npm run build >"$RUN/frontend-build.log" 2>&1) \
      || { echo "XATO: frontend build ($RUN/frontend-build.log)"; return 1; }
  fi
}

start_one() {
  local name=$1 pid
  if systemd_active "$name"; then echo "  $name: systemd boshqaradi (kassa3-$name), tegilmadi"; return; fi
  if user_unit "$name"; then
    if systemctl --user start "kassa3-$name"; then echo "  $name: ishga tushdi (systemd --user)"
    else echo "  $name: XATO (journalctl --user -u kassa3-$name)"; fi
    return
  fi
  pid=$(pid_of "$name")
  if alive "$pid"; then echo "  $name: allaqachon ishlayapti (pid $pid)"; return; fi
  # sinov yugurishlari (--files, --duration) boshqaruvga olinmaydi
  pid=$(find_running "$name" || true)
  if alive "$pid"; then
    echo "$pid" >"$RUN/$name.pid"
    echo "  $name: qo'lda ishga tushirilgan jarayon boshqaruvga olindi (pid $pid)"
    return
  fi
  # setsid: o'z jarayon guruhi (to'xtatishda bolalari ham to'xtaydi)
  setsid bash -c "exec $(cmd_of "$name")" >>"$RUN/$name.log" 2>&1 < /dev/null &
  echo $! >"$RUN/$name.pid"
  sleep 0.5
  if alive "$!"; then echo "  $name: ishga tushdi (pid $!)"; else echo "  $name: XATO, darhol to'xtadi ($RUN/$name.log)"; fi
}

stop_one() {
  local name=$1 pid
  if user_unit "$name" && systemctl --user is-active --quiet "kassa3-$name"; then
    systemctl --user stop "kassa3-$name" && echo "  $name: to'xtatildi (systemd --user)"
    return
  fi
  pid=$(pid_of "$name")
  if ! alive "$pid"; then rm -f "$RUN/$name.pid"; return; fi
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
  for _ in $(seq 1 30); do alive "$pid" || break; sleep 0.5; done
  if alive "$pid"; then
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
    echo "  $name: majburan to'xtatildi (pid $pid)"
  else
    echo "  $name: to'xtatildi (pid $pid)"
  fi
  rm -f "$RUN/$name.pid"
}

status() {
  for s in $ALL; do
    local pid; pid=$(pid_of "$s")
    if systemd_active "$s"; then printf "  %-9s systemd (kassa3-%s)\n" "$s" "$s"
    elif user_unit "$s"; then
      printf "  %-9s systemd --user: %s\n" "$s" "$(systemctl --user is-active "kassa3-$s")"
    elif alive "$pid"; then printf "  %-9s ishlayapti (pid %s)\n" "$s" "$pid"
    else printf "  %-9s to'xtagan\n" "$s"; fi
  done
}

case "${1:-}" in
  start)
    [[ -x "$PY" ]] || { echo "XATO: .venv yo'q (uv sync)"; exit 1; }
    [[ -f .env ]] || { echo "XATO: .env yo'q (.env.example dan nusxa oling)"; exit 1; }
    if [[ -z "${NO_DEPS:-}" ]]; then
      check_deps || exit 1
      "$PY" -m alembic upgrade head >"$RUN/migrate.log" 2>&1 \
        || { echo "XATO: migratsiya ($RUN/migrate.log)"; exit 1; }
    fi
    if [[ " $SERVICES " == *" web "* ]]; then build_frontend || exit 1; fi
    echo "Xizmatlar:"
    for s in $SERVICES; do start_one "$s"; done
    [[ " $SERVICES " == *" web "* ]] && echo "Panel: http://$WEB_HOST:$WEB_PORT"
    ;;
  stop)
    echo "To'xtatilmoqda:"
    for s in $(echo "$SERVICES" | tr ' ' '\n' | tac); do stop_one "$s"; done
    ;;
  restart) "$0" stop; "$0" start ;;
  status) status ;;
  logs) tail -n 50 -F "$RUN"/*.log ;;
  *) echo "Foydalanish: $0 start|stop|restart|status|logs"; exit 2 ;;
esac
