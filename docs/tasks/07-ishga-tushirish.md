# 7-bosqich: Ishga tushirish

Maqsad: Ubuntu 26 serverda barqaror, o'zi tiklanadigan ishlash. Docker ishlatilmaydi.

## [~] T7.1 O'rnatish skripti
- `deploy/install.sh`: tizim foydalanuvchisi, `uv` muhit, frontend build, Alembic migratsiya, papkalar.
- `.env` foydalanuvchi tomonidan to'ldiriladi (DB, Redis, kamera login/parol, Telegram token).

**Natija:** toza Ubuntu 26 da skript qayta ishga tushirilsa ham xatosiz ishlaydi.

Holat: `deploy/install.sh` (idempotent): paketlar (postgresql, redis, ffmpeg), GPU guruhlari, `.env` (bo'lmasa namunadan yaratib to'xtaydi, 600 huquq), `uv sync --frozen`, frontend build, ma'lumotlar papkalari, Alembic, modellar va muhit tekshiruvi, systemd xizmatlari, ixtiyoriy HTTPS. Sintaksis tekshirilgan. Qolgani: toza serverda sinash (sudo kerak).

## [~] T7.2 systemd xizmatlari
- `kassa-recorder`, `kassa-vision`, `kassa-web`, `kassa-notifier`: avtomatik ishga tushish va qayta tiklanish.
- Biri to'xtasa boshqalari ishlayveradi.

**Natija:** jarayonni o'ldirish va serverni qayta yoqish sinovi.

Holat: `deploy/systemd/` da `kassa-web`, `kassa-vision`, `kassa-recorder`, `kassa-notifier` (`Restart=always`, har biri mustaqil, `.env` dan), `kassa-backup.timer`. Qolgani: o'rnatib, o'ldirish va qayta yoqish sinovi.

## [x] T7.3 Zaxira nusxa va saqlash
- `pg_dump` systemd timer, zaxira muddati.
- Video va klip saqlash muddati, disk to'lishidan ogohlantirish.

**Natija:** zaxiradan tiklash sinovi.

Holat: `deploy/backup.sh` (pg_dump custom format + yuz rasmlari, 14 kun saqlanadi, har kuni 03:00 timer), `deploy/restore.sh`. Tiklash sinovi: vaqtinchalik bazaga tiklangan nusxa asl bilan bir xil (foydalanuvchilar, kameralar, migratsiya versiyasi). Video saqlash muddati va hajm chegarasi (`max_recordings_gb`), disk 10% dan kam qolsa panelda ogohlantirish va kuniga bir marta Telegram.

## [~] T7.4 Tarmoq va xavfsizlik
- Lokal tarmoq; boshqa kompyuterdan kirish bo'lsa Caddy orqali HTTPS.
- Default admin paroli almashtirilgani tekshiriladi.

**Natija:** boshqa kompyuterdan HTTPS orqali kirish.

Holat: `deploy/Caddyfile` (`tls internal`, MJPEG buferlanmaydi), `HTTPS=1 deploy/install.sh`. Standart admin paroli (admin123) almashtirilmagan bo'lsa bosh sahifada ogohlantirish. ffmpeg xato xabarlarida kamera paroli yashiriladi. NTP faqat lokal tarmoqqa ochiq. Qolgani: boshqa kompyuterdan HTTPS sinovi.

## [x] T7.5 Loglar va monitoring
- loguru, fayllarni aylantirish; GPU harorati, kadr tezligi, kechikish panelda.

**Natija:** loglar disk to'ldirmaydi; ko'rsatkichlar panelda.

Holat: loguru fayllari 50 MB dan aylanadi, 10 tagacha (gz). GPU (harorat, yuklama, xotira, quvvat) `vision` dan 10 s da bir Redis'ga, bosh sahifada GPU, disk, kameralar kadr tezligi; ogohlantirishlar: standart parol, disk kam, GPU harorati ≥85°C, yozuv to'xtagan.

## [~] T7.6 Yuklama va qabul sinovlari
- RTX 4090 da 3 oqim katta modellar bilan: hamma kamera 25 kadr/s, kechikish ≤200 ms; 7 oqimga kengayish imkoni.
- O'qitish va tahlil bir vaqtda ishlaganda kadr tushmasligi.
- 24 soat uzluksiz ishlash.
- Qabul mezoni: kirish/chiqish ≥95%, ishdan tashqari odam ≥95%, qo'l hodisalari ≥80%.

**Natija:** qabul hisoboti.

Holat: `tools/loadtest.py`, natija [docs/qabul/yuklama.md](../qabul/yuklama.md): 3 oqim ~24.2 kadr/s, kechikish ≤72 ms; 7 oqim ~16 kadr/s (sikl bosqichlarga bo'linishi kerak). Detektor paketi dinamik qilindi. Qolgani: 7 oqim uchun sikl, 24 soatlik sinov, qabul mezonlari (haqiqiy ma'lumotda).

## [x] T7.7 Qo'llanma
- Admin va kuzatuvchi uchun qo'llanma (o'zbek tilida), o'rnatish va yangi kassa qo'shish tartibi.

**Natija:** `docs/` da qo'llanma.

Holat: [docs/QOLLANMA.md](../QOLLANMA.md): rollar, kuzatuvchi va admin uchun barcha sahifalar, kalibrovka, xodimlarni ro'yxatga olish, Telegram, belgilash va aniqlik, o'rnatish, zaxira va tiklash, yangi kassa qo'shish, muammolar jadvali.
