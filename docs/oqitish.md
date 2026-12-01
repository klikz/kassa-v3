# Modellarni o'qitish (T5.2-T5.4)

O'qitish shu serverda (RTX 4090), ma'lumot tashqariga chiqmaydi. Belgilash: [belgilash.md](belgilash.md).

## Muhit
```bash
deploy/train_env.sh        # bir marta: ~/.local/share/kassa-train (torch, CUDA)
T=~/.local/share/kassa-train/bin/python
```
Muhit loyiha muhitidan alohida: unga faqat torch o'rnatiladi, qolgan kutubxonalar (numpy, opencv,
onnx, onnxruntime, sqlalchemy) loyiha muhitidan `.pth` orqali olinadi. Torch uv keshida bo'lsa
internetsiz o'rnatiladi. Skriptlar loyiha papkasidan ishga tushiriladi.

Quvurni ma'lumotsiz tekshirish (soxta namunalar, natija vaqtinchalik papkada, reyestrga
qo'shilmaydi):
```bash
$T -m train.hand_image --synthetic 400 --epochs 5
$T -m train.money_det --synthetic 300 --epochs 20
$T -m train.reid_adapter --synthetic 400 --epochs 40
```

## 1. Qo'l harakati: pul berdi / so'rashdi / boshqa narsa (T5.3)
1. Rasmlar avtomatik yig'iladi: har qo'l kontaktida `vision` konturli rasm va model kirishini
   (kontakt atrofidan 3 kadr kesmasi) saqlaydi (`data/labeling/hand/`, `label_samples` jadvali).
2. Admin panelda **Rasm belgilash** (`/labeling`) sahifasida har rasmni belgilaydi
   ([belgilash.md](belgilash.md)).
3. O'qitish (bazadan o'qiydi): `$T -m train.hand_image --epochs 40 --register`
   -> `models/hand_action_<sana>.onnx` va `.json` hisobot (har sinf precision/recall/F1,
   chalkashlik matritsasi, macro F1).

Sinflar: `pul_berish`, `qol_berish`, `boshqa_buyum`, `hodisa_emas` ("Yaroqsiz" o'qitishga
kirmaydi). Faollashtirilgach 2-bosqich qo'l kontaktini `money_transfer` / `handshake` /
`item_transfer` ga o'zgartiradi yoki "hodisa emas" deb rad etadi.

### 1a. Qo'l harakatidan hukm (rasm modelisiz)
2-bosqich har qo'l kontaktida bilaklar harakati belgilarini saqlaydi (`stage2_result.motion`:
eng kichik masofa, ushlab turish, tegish, silkitish, o'ng qo'l–o'ng qo'l; `app/logic/handmotion.py`).
Belgilangan ("pul berish" / "qo'l berish") hodisalar va cv_grok yozuvlaridan logistik regressiya:
```bash
uv run python -m tools.train_hand_motion --cvgrok /home/ai/Desktop/cv_grok          # hisobot
uv run python -m tools.train_hand_motion --cvgrok /home/ai/Desktop/cv_grok --save   # yoqish
```
Saqlansa va rasm modeli turini aniqlamasa: p(pul) ≥ 0.8 -> `money_transfer`, ≤ 0.2 -> `handshake`,
oralig'i noaniq. 2026-11-30 holati: 89 namuna (cv_grok), kesishgan tekshiruv aniqligi 70%
(hammasini "pul" deyish 75%) - saqlanmagan, o'z belgilarimiz yig'ilishi kerak.

## 2. Pul va buyum detektori (T5.2)
1. Stol kesimlari: `uv run python -m tools.build_datasets money-frames --per-clip 6`
   -> `data/labeling/money/` (rasmlar, `tasks.json`, `labeling_config.xml`).
2. Label Studio'da alohida loyiha (rasm, to'rtburchak): `pul`, `hujjat`, `telefon`, `boshqa`.
   Eksport: `data/labeling/money/export.json`.
3. `$T -m train.money_det --export data/labeling/money/export.json --epochs 80 --register`
   -> mAP50, kichik obyektlar mAP50, sinf bo'yicha AP.

## 3. Re-ID adapteri (T5.4)
1. `uv run python -m tools.build_datasets reid` -> `data/datasets/reid.npz` (bazadagi kiyim
   namunalari; bir sessiya = bir odam; faqat adaptersiz model vektorlari).
2. `$T -m train.reid_adapter --epochs 60 --register` -> test to'plamida Rank-1, mAP, to'g'ri
   bog'lanish ulushi (maqsad ≥85%), adaptersiz natija bilan yonma-yon.

## Faollashtirish
```bash
uv run python -m tools.models list
uv run python -m tools.models activate hand_action hand_action_20261215_1030.onnx
sudo systemctl restart kassa-vision
```
Yangi model faqat asosiy ko'rsatkichi (qo'l harakati: macro F1, detektor: mAP50, re-ID: Rank-1)
joriy modeldan yomon bo'lmasa faollashadi; `rollback` bilan qaytariladi.

`vision` ishga tushganda:
- `hand_action` faol bo'lsa stol hodisalarining 2-bosqichi shu model bilan (`money_detector` ham
  bo'lsa u ham); qo'l kontakti `money_transfer` / `handshake` / `item_transfer` ga o'zgaradi yoki
  "uzatish yo'q" deb rad etiladi;
- `reid_adapter` faol bo'lsa kiyim vektorlari adapterdan o'tadi (yangi namunalar yangi fazo nomi
  bilan yoziladi).

## Baholash (stol hodisalari)
`uv run python -m tools.eval_desk --days 14 --md docs/qabul/stol.md` — sahnalashtirilgan yozuvlar
bo'yicha recall/precision, 2-bosqichda soxta hodisalar kamayishi, qo'l egasi aniqligi.
