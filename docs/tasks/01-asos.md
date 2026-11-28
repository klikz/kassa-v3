# 1-bosqich: Asos

Maqsad: kamerasiz ishlaydigan karkas: loyiha tuzilmasi, ma'lumotlar bazasi, auth, web panel, xona chizmasi. Video manbasi sifatida yozib olingan fayl va veb-kamera ishlatiladi.

## [x] T1.1 Loyiha karkasi
- `pyproject.toml` (`uv`, Python 3.12), ruff, pytest, loguru sozlamasi.
- `app/` papkalari: `capture`, `vision`, `logic`, `storage`, `web`, `notify`; `tools/`, `deploy/`, `tests/`.
- `frontend/`: Vite + React 19 + TypeScript + Tailwind + shadcn/ui, oxlint (Vite shabloni standarti, ESLint o'rniga), Vitest. shadcn/ui komponentlari kerak bo'lganda T1.9 da qo'shiladi.
- `.env.example`: `DATABASE_URL`, `REDIS_URL`, `CAMERA_USER`, `CAMERA_PASSWORD`, `DATA_DIR` (Telegram token panel orqali kiritiladi).
- Sozlamalar `pydantic-settings` orqali.

**Natija:** `uv run pytest` va `npm run build` bo'sh loyihada o'tadi, ruff va ESLint toza.

## [x] T1.2 Muhit va GPU tekshiruvi
- `tools/check_env.py`: NVIDIA drayver, CUDA, ONNX Runtime (TensorRT va CUDA bajaruvchilari), FFmpeg (NVDEC), PostgreSQL va Redis ulanishi.
- Ubuntu 26 bilan GPU kutubxonalari versiyalari mosligini aniqlash va qotirish.

**Natija:** skript har bandni OK/XATO bilan chiqaradi; RTX 4090 da namunaviy ONNX model TensorRT'da ishlaydi.

Holat: `uv run python -m tools.check_env --onnx-test`. Qotirilgan versiyalar: NVIDIA drayver 595.99 (CUDA 13.2), onnxruntime-gpu 1.32.0 (pip orqali CUDA 13 + cuDNN 9), TensorRT 10.16 (`tensorrt-cu13<11`, chunki onnxruntime 1.32 TensorRT 10 bilan yig'ilgan, 11 mos emas), FFmpeg 9.0 (h264/hevc_cuvid). Namunaviy model: CUDA 3.0 ms, TensorRT FP16 2.6 ms/kadr. GPU kutubxonalarini yuklash: `app/vision/runtime.py`.

## [x] T1.3 Ma'lumotlar bazasi sxemasi
- SQLAlchemy 2 modellari va Alembic migratsiyasi: `users`, `persons`, `face_embeddings`, `appearance_samples`, `sessions`, `session_links` (usul va ishonch bilan), `tracks`, `events`, `event_reviews`, `cameras`, `zones`, `floorplans` (versiyali), `calibrations`, `schedules`, `holidays`, `settings`, `audit_log`, `telegram_queue`.
- Alohida `kassa` bazasi va foydalanuvchisi uchun yo'riqnoma.

**Natija:** `alembic upgrade head` toza bazada ishlaydi, `downgrade` ham.

## [x] T1.4 Video manbalari
- Umumiy interfeys: RTSP, video fayl, veb-kamera.
- RTSP manzil: IP + kanal yoki to'liq URL (bir IP'da bir nechta kanal bo'lishi mumkin).
- Uzilganda avtomatik qayta ulanish, kadr vaqti (RTSP vaqt belgisi, bo'lmasa tizim vaqti).
- FFmpeg NVDEC orqali dekodlash.

**Natija:** fayl va veb-kameradan kadrlar barqaror o'qiladi; manba uzilsa qayta ulanadi.

## [x] T1.5 `recorder` jarayoni
- Har kamera uchun qayta kodlamasdan segmentlab yozish.
- Berilgan vaqt oralig'idan klip kesish.
- Saqlash muddati bo'yicha tozalash (uzluksiz video 7 kun, kliplar 90 kun, sozlanadi).

**Natija:** video fayldan "kamera" sifatida yoziladi, klip kesiladi, eski segmentlar o'chadi.

Holat: `uv run python -m app.capture.recorder`. 60 s li `.mkv` segmentlar (`recordings/<kamera>/YYYYMMDD-HHMMSS.mkv`, soat bo'yicha tekislangan), klip mp4 (`hvc1`/`avc1`), muddati o'tganlar va disk to'lganda eng eskilari o'chadi. Kamera ro'yxati bazadan har 30 s da yangilanadi, holat Redis'ga yoziladi. Fayl va haqiqiy kassir kamerasida tekshirildi. Saqlash muddatini `/settings` dan o'qish T2.12 da.

## [x] T1.6 Auth
- Login/parol, argon2 xesh, sessiya Redis'da, HttpOnly + SameSite cookie, CSRF.
- Noto'g'ri urinishlarni cheklash.
- Birinchi ishga tushishda `admin` / `admin123` yaratiladi, parol o'zgarmaguncha ogohlantirish.
- Rasm, klip, jonli oqim va WebSocket ham faqat kirgan foydalanuvchiga.

**Natija:** auth testlari: kirmagan foydalanuvchi 401, sessiya bekor qilinsa darhol ishlamaydi.

## [x] T1.7 Rollar
- `admin` va `kuzatuvchi`. Kuzatuvchining har qanday o'zgartiruvchi so'rovi (login/chiqishdan tashqari) 403.
- Umumiy dependency, har yangi endpoint avtomatik himoyalanadi.

**Natija:** testda barcha o'zgartiruvchi endpointlar kuzatuvchi uchun 403 qaytarishi avtomatik tekshiriladi.

## [x] T1.8 Foydalanuvchilar
- API va `/users`, `/users/:id`, `/profile` sahifalari: yaratish, tahrirlash, parolni tiklash, o'chirib qo'yish.
- Roli o'zgargan yoki o'chirilgan foydalanuvchi sessiyasi darhol bekor bo'ladi; oxirgi faol admin o'chmaydi.

**Natija:** UI orqali kuzatuvchi yaratib, u bilan kirib, o'zgartira olmasligi tekshiriladi.

Holat: API (`/api/users`, testlar bilan) va `/users`, `/users/:id`, `/profile` sahifalari tayyor. Brauzerda qo'lda tekshirish hali qilinmagan.

## [x] T1.9 Web panel karkasi
- Yon menyu, yorug'/qorong'i mavzu, React Router bilan rejadagi barcha URL'lar, filtrlar URL'da.
- Auth himoyasi, rolga qarab menyu va tugmalar.
- Yuklanish, bo'sh va xato holatlari; telefon va planshet o'lchami.
- FastAPI yig'ilgan statik fayllarni beradi, istalgan URL to'g'ridan-to'g'ri ochiladi.

**Natija:** har URL yangilanganda ham ochiladi, mavzu saqlanadi.

Holat: karkas tayyor, panel porti **8800** (serverda 8000 band). Hali yozilmagan sahifalar "tayyor emas" belgisi va task raqami bilan ochiladi. Brauzerda vizual tekshirish hali qilinmagan.

## [x] T1.10 Kameralar va zonalar
- `/cameras`: kamera qo'shish (ID, nom, IP/kanal yoki RTSP URL, vazifa, kassa raqami), holati, oxirgi kadr.
- Parol UI'da ko'rsatilmaydi; standart qiymat `.env` dan.
- `/cameras/:id/zones`: kadr ustida zona va chiziq chizish (react-konva).
- Boshlang'ich yozuvlar: `cam-general` (192.168.0.52), `cam-k1-customer` (192.168.0.24), `cam-k1-cashier` (192.168.0.21).

**Natija:** video fayl manbali kamera qo'shilib, ustida zona chiziladi va saqlanadi.

Holat: API va sahifalar tayyor. Uchala 1-kassa kamerasidan panel orqali kadr olinadi (~1.5 s). Kamera uchun alohida parol `.env` da `CAM_<ID>_PASSWORD` (UI'dan parol kiritish hali yo'q). Zona muharriri brauzerda qo'lda tekshirilmagan.

## [x] T1.11 Xona chizmasi muharriri
- `/floorplan`: xona o'lchami, devor, ustun, eshiklar (mijoz va xodim), stollar (kassir va mijoz tomoni bilan), kameralar (joyi, balandligi, yo'nalishi, ko'rish burchagi).
- Chizma versiyalanadi.
- Kameralar qamrovi va bo'sh joylar ko'rsatiladi.

**Natija:** 1-kassa xonasi chiziladi, kamera qamrovi va bo'sh joylar ko'rinadi.

Holat: muharrir, versiyalar va qamrov xaritasi (0/1/2+ kamera, bo'sh joylar ro'yxati) tayyor. Hozirgi namunaviy chizma (8×6 m) taxminiy: haqiqiy o'lchamlar T3.3 da kiritiladi.

## [x] T1.12 Kalibrovka
- Kamera kadrida va chizmada kamida 4 ta mos nuqta → homografiya (pol va stol tekisligi alohida).
- Kalibrovka xatosini ko'rsatish.
- Chizmadan eshik zonasi, kirish/chiqish chiziqlari, stol zonalari va tomonlar avtomatik hosil bo'ladi.

**Natija:** video faylda kalibrovka xatosi ko'rsatiladi; zonalar kadrga to'g'ri tushadi.

Holat: homografiya kadrning nisbiy koordinatalarida (0..1) saqlanadi. Xato 5+ nuqtada leave-one-out, 4 nuqtada esa 0 (ogohlantirish bilan), alohida tekshiruv nuqtalari ham qo'llab-quvvatlanadi. Kalibrovka saqlanganda eshik zonasi, kirish chizig'i, stol, stol o'rtasi, kassir/mijoz tomonlari kadrga avtomatik tushadi (kadr chegarasida kesiladi). Sun'iy homografiyada testlangan; haqiqiy xona kalibrovkasi T3.3 da.
