#!/usr/bin/env bash
# Tizim yonganda xizmatlar o'zi ishga tushishi: foydalanuvchi systemd xizmatlari (sudo kerak emas).
# `deploy/systemd/` shablonlaridan yasaladi. Keyin `make start|stop|restart|status` shularni
# boshqaradi, chiqish loglari avvalgidek .run/<xizmat>.log da.
#
#   deploy/autostart.sh install    # yoqish va hozir ishga tushirish
#   deploy/autostart.sh remove     # o'chirish
#
# Joriy terminalning PATH va LD_LIBRARY_PATH i (CUDA, ffmpeg) xizmatlarga yoziladi: ular
# o'zgarsa `install` ni qayta ishga tushiring. Server (alohida foydalanuvchi) uchun
# `deploy/install.sh`.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR="$(pwd)"
UNITS="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
SERVICES="web vision desk recorder notifier"
WEB_HOST="${WEB_HOST:-$(grep -E '^WEB_HOST=' .env 2>/dev/null | cut -d= -f2- || true)}"
WEB_HOST="${WEB_HOST:-127.0.0.1}"

case "${1:-}" in
  install)
    mkdir -p "$UNITS" .run
    for s in $SERVICES; do
      # User= va tizim xizmatlariga bog'lanish foydalanuvchi systemd'sida ishlamaydi; baza hali
      # tayyor bo'lmasa Restart=always qayta uradi
      sed -e '/^User=/d' -e '/^After=/d' -e '/^Wants=/d' \
        -e "s#^WantedBy=multi-user.target#WantedBy=default.target#" \
        -e "s#@DIR@#$DIR#g" -e "s#@WEB_HOST@#$WEB_HOST#g" \
        -e "/^\[Unit\]/a StartLimitIntervalSec=0" \
        -e "/^\[Service\]/a Environment=\"PATH=$PATH\" \"LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}\"\nStandardOutput=append:$DIR/.run/$s.log\nStandardError=append:$DIR/.run/$s.log" \
        "deploy/systemd/kassa3-$s.service" >"$UNITS/kassa3-$s.service"
    done
    # migratsiya panel ishga tushishidan oldin
    sed -i "/^ExecStart=/i ExecStartPre=$DIR/.venv/bin/python -m alembic upgrade head" \
      "$UNITS/kassa3-web.service"
    sed -e '/^User=/d' -e '/^After=/d' -e "s#@DIR@#$DIR#g" \
      deploy/systemd/kassa3-backup.service >"$UNITS/kassa3-backup.service"
    cp deploy/systemd/kassa3-backup.timer "$UNITS/"
    systemctl --user daemon-reload
    NO_DEPS=1 SERVICES="$SERVICES" deploy/run.sh stop  # qo'lda ishlayotganlari ikkilanmasin
    [[ -f frontend/dist/index.html ]] || (cd frontend && npm ci && npm run build)
    for s in $SERVICES; do systemctl --user enable --now "kassa3-$s"; done
    systemctl --user enable --now kassa3-backup.timer
    # foydalanuvchi tizimga kirmasa ham yonishda ishga tushsin
    [[ "$(loginctl show-user "$(id -un)" -p Linger --value)" == yes ]] \
      || loginctl enable-linger || echo "Bajaring: sudo loginctl enable-linger $(id -un)"
    deploy/run.sh status
    ;;
  remove)
    for u in $(for s in $SERVICES; do echo "kassa3-$s.service"; done) kassa3-backup.timer; do
      systemctl --user disable --now "$u" 2>/dev/null || true
      rm -f "$UNITS/$u"
    done
    rm -f "$UNITS/kassa3-backup.service"
    systemctl --user daemon-reload
    ;;
  *) echo "Foydalanish: $0 install|remove"; exit 2 ;;
esac
