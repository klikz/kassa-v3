# Serverga o'rnatish yo'riqnomasi

## 1. PostgreSQL: alohida `kassa` bazasi va foydalanuvchisi
Mavjud lokal PostgreSQL ishlatiladi. Parolni o'zingiz tanlang:

```bash
sudo -u postgres psql <<'SQL'
CREATE ROLE kassa LOGIN PASSWORD 'KUCHLI_PAROL';
CREATE DATABASE kassa OWNER kassa ENCODING 'UTF8';
SQL
```

`.env` faylida:
```
DATABASE_URL=postgresql+psycopg://kassa:KUCHLI_PAROL@localhost:5432/kassa
```

Sxemani yaratish va yangilash:
```bash
uv run alembic upgrade head      # yangilash
uv run alembic downgrade -1      # bitta qadam orqaga
```

## 2. Redis
Mavjud lokal Redis ishlatiladi (`REDIS_URL=redis://localhost:6379/0`). Boshqa ilovalar bilan
to'qnashmaslik uchun alohida raqamli baza tanlash mumkin (`/1`, `/2`, ...).

## 3. Kameralar
`.env` da umumiy login va parol: `CAMERA_USER`, `CAMERA_PASSWORD`. 1-kassa kameralari:

| ID | Kamera | IP |
|---|---|---|
| `cam-general` | Umumiy | 192.168.0.52 |
| `cam-k1-customer` | Mijoz yuzi | 192.168.0.24 |
| `cam-k1-cashier` | Kassirga qaratilgan | 192.168.0.21 |

## 4. Muhitni tekshirish
```bash
uv run python -m tools.check_env --onnx-test
```

## 5. Modellar
```bash
uv run python -m tools.prepare_models
```
Yuklaydi (sha256 tekshiriladi) va `models/` ga joylaydi. Hammasi Apache-2.0:

| Fayl | Vazifa | Manba |
|---|---|---|
| `det_yolox_x_humanart.onnx` | Odam detektori (YOLOX-X, NMS dan oldin kesilgan) | OpenMMLab (mmpose rtmposev1 onnx_sdk) |
| `pose_rtmpose_x_body7_384x288.onnx` | 17 tana nuqtasi (RTMPose-x) | OpenMMLab |
| `face_yunet_2023mar.onnx` | Yuz aniqlash (YuNet) | OpenCV Zoo |
| `face_sface_2021dec.onnx` | Yuz vektori (SFace) | OpenCV Zoo |
| `reid_youtu_2021nov.onnx` | Kiyim bo'yicha tanish, re-ID vektori (768) | OpenCV Zoo (Tencent Youtu) |

TensorRT engine birinchi ishga tushishda quriladi (~2 daqiqa) va `models/trt_cache/` da saqlanadi.

## 6. Ishga tushirish va to'xtatish
```bash
make start      # PostgreSQL/Redis tekshiruvi, migratsiya, frontend build va barcha xizmatlar
make stop       # ishga tushirilgan xizmatlarni to'xtatish
make status     # qaysi xizmat ishlayapti
make logs       # xizmatlar chiqishi (.run/*.log)
make restart
make start SERVICES="web notifier"    # faqat ba'zilari
```
Xizmatlar: `web` (backend va panel, http://127.0.0.1:8801; boshqa kompyuterdan kirish uchun
`.env` da `WEB_HOST=0.0.0.0` yoki Caddy), `vision` (kameralar tahlili, GPU), `recorder`
(sessiyalar videosi), `notifier` (Telegram). PID va chiqish loglari `.run/` da, asosiy loglar
`DATA_DIR/logs` da. Avval qo'lda ishga tushirilgan jarayon topilsa qayta ishga tushirilmaydi,
boshqaruvga olinadi. Serverda doimiy ishlash uchun systemd (`deploy/install.sh`) afzal: systemd
xizmati faol bo'lsa `make start` unga tegmaydi.

### Tizim yonganda avtomatik ishga tushirish
```bash
make autostart       # foydalanuvchi systemd xizmatlari (sudo kerak emas), hozir ham ishga tushadi
make autostart-off   # bekor qilish
```
Shundan keyin `make start|stop|restart|status` shu xizmatlarni boshqaradi; kunlik zaxira (03:00) ham
yoqiladi. Terminalning `PATH` yoki `LD_LIBRARY_PATH` i o'zgarsa `make autostart` ni qayta bajaring.

## 7. Tahlil jarayoni (qo'lda, sinov uchun)
```bash
uv run python -m app.vision.main            # bazadagi yoqilgan kameralar
uv run python -m app.vision.main --files cam-general=video.mkv --duration 60 --no-db --report
```
Bosqichlarni o'chirish: `--no-pose`, `--no-face`, `--no-reid` (kiyim). `--files` rejimida kamera roli
ID dan aniqlanadi (`customer`, `cashier`, qolgani umumiy).


## Vaqt (NTP)
Kameralar soati shu serverdan olinadi (hodisalar vaqti va kameralar sinxronligi uchun):
```bash
echo "allow 192.168.0.0/22" | sudo tee /etc/chrony/conf.d/kassa-lan.conf
sudo systemctl restart chrony
sudo ufw allow from 192.168.0.0/22 to any port 123 proto udp
uv run python -m tools.configure_cameras --ntp <server IP> --skip stream --apply
```
