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
