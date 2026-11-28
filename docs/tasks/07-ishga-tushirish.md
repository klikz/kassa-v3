# 7-bosqich: Ishga tushirish

Maqsad: Ubuntu 26 serverda barqaror, o'zi tiklanadigan ishlash. Docker ishlatilmaydi.

## [ ] T7.1 O'rnatish skripti
- `deploy/install.sh`: tizim foydalanuvchisi, `uv` muhit, frontend build, Alembic migratsiya, papkalar.
- `.env` foydalanuvchi tomonidan to'ldiriladi (DB, Redis, kamera login/parol, Telegram token).

**Natija:** toza Ubuntu 26 da skript qayta ishga tushirilsa ham xatosiz ishlaydi.

## [ ] T7.2 systemd xizmatlari
- `kassa-recorder`, `kassa-vision`, `kassa-web`, `kassa-notifier`: avtomatik ishga tushish va qayta tiklanish.
- Biri to'xtasa boshqalari ishlayveradi.

**Natija:** jarayonni o'ldirish va serverni qayta yoqish sinovi.

## [ ] T7.3 Zaxira nusxa va saqlash
- `pg_dump` systemd timer, zaxira muddati.
- Video va klip saqlash muddati, disk to'lishidan ogohlantirish.

**Natija:** zaxiradan tiklash sinovi.

## [ ] T7.4 Tarmoq va xavfsizlik
- Lokal tarmoq; boshqa kompyuterdan kirish bo'lsa Caddy orqali HTTPS.
- Default admin paroli almashtirilgani tekshiriladi.

**Natija:** boshqa kompyuterdan HTTPS orqali kirish.

## [ ] T7.5 Loglar va monitoring
- loguru, fayllarni aylantirish; GPU harorati, kadr tezligi, kechikish panelda.

**Natija:** loglar disk to'ldirmaydi; ko'rsatkichlar panelda.

## [ ] T7.6 Yuklama va qabul sinovlari
- RTX 4090 da 3 oqim katta modellar bilan: hamma kamera 25 kadr/s, kechikish ≤200 ms; 7 oqimga kengayish imkoni.
- O'qitish va tahlil bir vaqtda ishlaganda kadr tushmasligi.
- 24 soat uzluksiz ishlash.
- Qabul mezoni: kirish/chiqish ≥95%, ishdan tashqari odam ≥95%, qo'l hodisalari ≥80%.

**Natija:** qabul hisoboti.

## [ ] T7.7 Qo'llanma
- Admin va kuzatuvchi uchun qo'llanma (o'zbek tilida), o'rnatish va yangi kassa qo'shish tartibi.

**Natija:** `docs/` da qo'llanma.
