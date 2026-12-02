# Ubuntu'da birinchi ishga tushirish va sinov

kassa-v3 kassa-v2 va cv_grok bilan bitta serverda yonma-yon o'rnatiladi: alohida baza
(`kassa_v3`), Redis bazasi (`/1`) va kalitlari (`kassa3:`), papka (`/var/lib/kassa3`), port
(**8801**), systemd nomlari (`kassa3-*`). Eski dasturlarga tegmaydi.

> **Bir vaqtda ishlatmang.** Mijoz kamerasi ikki dasturga birga ulanganda `453 Not Enough Bandwidth`
> beradi. Jonli sinovda avval kassa-v2 va cv_grok ni to'xtating. Yozuv ustidagi sinov (5-bo'lim)
> uchun to'xtatish shart emas.

## 1. Kod va baza
```bash
git clone https://github.com/klikz/kassa-v3.git ~/Desktop/kassa-v3 && cd ~/Desktop/kassa-v3
sudo -u postgres psql -c "CREATE DATABASE kassa_v3 OWNER kassa ENCODING 'UTF8'"
cp .env.example .env        # DATABASE_URL, REDIS_URL=.../1, CAMERA_USER/PASSWORD, DATA_DIR
sudo mkdir -p /var/lib/kassa3 && sudo chown $USER /var/lib/kassa3
make install                # uv sync va npm ci
```
`uv.lock` ga `shapely` qo'shilgan; o'zgarsa `uv lock` ni qayta ishga tushiring.

## 2. kassa-v2 dan sozlamalar (kalibrovka, kameralar, yuzlar)
```bash
deploy/import_v2.sh ~/Desktop/kassa-v2
```
Olinadi: kameralar, chizma, kalibrovka, zonalar, shaxslar va yuzlar, jadval, foydalanuvchilar.
Olinmaydi: sessiya, hodisa, Telegram chatlari va **bot tokeni**. kassa-v3 uchun @BotFather da alohida
test bot oching va panelda kiriting: bitta tokenni ikki dastur o'qisa xabar va tugmalar yo'qoladi.

## 3. Modellar
```bash
uv run python -m tools.prepare_models    # RTMW-l 384x288 va 256x192 ham (har biri ~210 MB)
```
RTMW sha256 qiymati birinchi yuklashda chiqadi: uni `tools/prepare_models.py` dagi `SOURCES` ga yozing.

Pul / salomlashish taxmini og'irliklari cv_grok serverida (git'da yo'q):
```bash
uv run python -m tools.train_judge --import-from ~/Desktop/cv_grok/models/kassa/judge
```
Bo'lmasa ham ishlaydi: uchrashuvlar taxminsiz "Qo'llar uchrashdi" bo'ladi.

## 4. Testlar va ishga tushirish
```bash
createdb kassa_v3_test 2>/dev/null || sudo -u postgres createdb -O kassa kassa_v3_test
TEST_DATABASE_URL=postgresql+psycopg://kassa:PAROL@localhost/kassa_v3_test uv run pytest -q
make lint
make start && make status                # web, vision, desk, recorder, notifier
```
Panel: http://127.0.0.1:8801. `.run/desk.log` da har kassa va kameralari ko'rinishi kerak.

## 5. O'lchov (0-bosqich)
1. **Kameralar vaqti**: `uv run python -m tools.sync_check`. Ikki kassa kamerasi farqi 0.3 s dan katta
   bo'lsa ayting: cv_grok'ning OSD soat o'quvchisi (`clock.py`, `digits.py`) qo'shiladi.
2. **Oynalar** (20-30 ta: pul, salomlashish, stoldan olish, hodisasiz tashrif):
   ```bash
   uv run python -m tools.replay_check add-window pul1 --from "2026-12-03 10:15:00" \
       --to "2026-12-03 10:17:00" --expect money_transfer@42
   uv run python -m tools.replay_check run --md docs/qabul/replay.md
   ```
   Yozuvlar kassa-v3 ning `data/recordings` papkasidan olinadi.
3. **Loglar ustida sozlash** (GPU'siz, soniyalarda):
   ```bash
   uv run python -m tools.desk_replay --from "2026-12-03 09:00" --to "2026-12-03 18:00" \
       --set contact_ratio=0.4
   ```
4. **cv_grok bilan solishtirish**: `--cvgrok <recordings/kassa/plog/<task>> --zones zonalar.json`.
5. **Log hajmi**: `du -sh /var/lib/kassa3/plog/*`; kerak bo'lsa `/settings` da kunlar kamaytiriladi.

Mezon: qo'l uchrashuvi recall ≥ 90%, salomlashishni pul deyish ≤ 3%, mijozlar aralashishi ≤ 1%.

## 6. Model nomzodlari
| Nomzod | Tayyorlash | Yoqish |
|---|---|---|
| RTMW 256x192 (yengil) | `prepare_models` | `tools.models add wholebody models/wholebody_rtmw_l_256x192.onnx`, `activate` |
| RF-DETR-L | `deploy/rfdetr_env.sh` | `tools.models add detector ...`, `activate` |
| BoT-SORT + ReID | tayyor | `/settings` → Tahlil → Kuzatuvchi |
| McByte | `uv pip install "trackers[mask]"` (SAM va Cutie vaznlari shartlarini o'qing) | `/settings` |
| HOI-DETR (soya) | `deploy/hoi_env.sh` | chiqargan buyruq bilan ishchini ishga tushiring |
| V-JEPA 2.1 | `train/vjepa_export.py`, keyin `train/handclip.py` (300+ belgi) | `tools.models activate handclip ...` |

Hammasini bitta jadvalda o'lchash: `uv run python -m tools.compare_models` → `docs/qabul/modellar.md`.
Asosiydan yomon chiqqan nomzodni yoqmang; qaytarish: `tools.models rollback <vazifa>`.

## 7. Belgilash va o'qitish
Telegram xabari ostidagi tugmalar (💵 🤝 📦 ❌) va panel (`/sessions/:id`, `/labeling`) bitta joyga
yoziladi. 30+ belgidan keyin `uv run python -m tools.train_judge`, 300+ dan keyin V-JEPA. Topilmagan
uchrashuv sessiya sahifasida videoning o'sha joyida qo'shiladi (recall shundan hisoblanadi).

## 8. Soya rejimi (3-5 kun)
Test bot chatida ishlating, har kuni: `/accuracy`, `.run/*.log`, GPU va kadr tezligi. Mezon
bajarilsa asosiy chatga o'tiladi. Sinovda ko'rilishi kerak bo'lgan holatlar:
ketma-ket ikki mijoz · ikki mijoz bir vaqtda · keyin kirgan oldin chiqishi · kelgan zahoti
salomlashish · kassirning o'zi stoldan olishi (hodisa yo'q) · hodisasiz tashrif (xabar, mehmon va
trek yo'q) · 5 daqiqalik sessiya boshi videoda bor · `desk` qayta ishga tushishi · ishdan tashqari vaqt.

## Muammolar
| Belgi | Tekshirish |
|---|---|
| Qo'l hodisasi yo'q | `.run/vision.log` da "RTMW modeli yo'q"; `/var/lib/kassa3/plog/<kamera>` da `kp` bo'shmi |
| Sessiya ochilmaydi | kamerada `till` (kassa raqami) va rol; chizmada stol; `customer_near_m` |
| Hodisada rasm yo'q | `vision` ishlayaptimi (kadrlar uning xotirasidan, 25 s) |
| Video boshi yo'q | `redis-cli -n 1 get kassa3:recorder_pins` (desk ishlamasa recorder hech narsani o'chirmaydi) |
| Telegram tugmasi javob bermaydi | chatga ruxsat; bot tokeni boshqa dasturda ishlatilmayaptimi |
| `stop` boshqa dasturni to'xtatdimi | `deploy/run.sh` faqat o'z papkasidagi jarayonlarni oladi |
