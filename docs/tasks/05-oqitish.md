# 5-bosqich: O'qitish

Maqsad: o'z videomizda modellarni o'qitib, pul va qo'l harakatlarini aniq ajratish. O'qitish RTX 4090 serverda, ma'lumot tashqariga chiqmaydi.

**O'qitish muhiti va tartibi:** [docs/oqitish.md](../oqitish.md). `deploy/train_env.sh` — alohida muhit (torch 2.15 CUDA, keshdan internetsiz o'rnatildi; loyiha kutubxonalari `.pth` orqali). Qo'l harakati rasmlari panelda belgilanadi, boshqa to'plamlar `tools/build_datasets.py` (loyiha muhitida), o'qitish `train/` (`hand_image`, `money_det`, `reid_adapter`). Har skript qotirilgan test to'plamida baholaydi, ONNX ga eksport qilib ONNX Runtime bilan solishtiradi va `--register` bilan reyestrga qo'shadi; faollashtirish `tools.models activate` (yomonroq bo'lsa rad etadi, T5.6). Har skriptda `--synthetic` (quvurni soxta ma'lumotda sinash) bor; uchala skript shu rejimda boshidan oxirigacha sinaldi.

## [~] T5.1 Belgilash muhiti
- Label Studio `uv` bilan alohida muhitda.
- Belgilash yo'riqnomasi: sinflar, chegaraviy holatlar.
- Yozuvlardan namunalarni avtomatik kesib yuklash (`tools/`).

**Natija:** belgilangan to'plam train/val/test ga bo'lingan, test to'plami qotirilgan.

Holat: qo'l harakati uchun belgilash **rasm orqali, panelda** (2026-11-30, foydalanuvchi talabi; Label Studio video belgilash olib tashlandi): har qo'l kontaktida `vision` avtomatik rasm oladi (`app/vision/labelcapture.py`, `app/logic/handfeat.py`): kontakt payti katta, pastda oldin/keyin kadrlari, ikki odamning qo'llari rol rangida va e'tibor beriladigan joy sariq kontur bilan; model uchun kontursiz 3 kadr kesmasi `.npz`. Jadval `label_samples` (migratsiya `6b1d0e4c2a77`). `/labeling` sahifasi (admin): tugmalar va klaviatura 1-4/0 bilan Pul berdi / So'rashdi / Boshqa narsa / Hodisa emas / Yaroqsiz, taklif (sahnalashtirilgan ssenariy yoki model), sinflar bo'yicha 200 tagacha progress, belgilanganlarni ko'rib tuzatish, auditda. Bo'linish 70/15/15 hodisa bo'yicha yaratilganda qotiriladi (`app/logic/splits.py`). Yo'riqnoma [docs/belgilash.md](../belgilash.md). Pul detektori (to'rtburchak) uchun Label Studio qoldi (`deploy/labelstudio.sh`). Qolgani: rasmlarni belgilash.

## [ ] T5.2 Pul va buyum detektori
- Sinflar: pul, hujjat, telefon, boshqa.
- Stol zonasi ≈1280 px kesimida o'qitish; nomzodlar 3-bosqich solishtiruvidan.
- Ikki kamera natijasini birlashtirish.

**Natija:** test to'plamida mAP va kichik obyektlar bo'yicha natija.

Holat: `train/money_det.py` — CenterNet uslubidagi detektor (S/4 chiqish, kichik obyektlar uchun), tayyor vaznlarsiz, stol kesimi 640 px (letterbox); ko'rsatkichlar mAP50, kichik obyektlar (<32 px) mAP50, sinf bo'yicha AP (`app/logic/trainmetrics.py`). Belgilash uchun stol kesimlari: `tools.build_datasets money-frames` (rasmlar + Label Studio vazifalari va RectangleLabels konfiguratsiyasi). Ish jarayonida `app/vision/moneydet.py`: ikkala kassa kamerasining stol kesimlarida, sinf bo'yicha eng yuqori ball bilan birlashtiriladi; 2-bosqichda qo'l harakati modeli ikkilanganda pul aniq ko'rinsa `money_transfer`. Soxta ma'lumotda: test mAP50 0.98. Qolgani: kesimlarni belgilash va o'qitish.

## [~] T5.3 Qo'l harakati: pul berdi / so'rashdi / boshqa narsa
- Ikki oqim: barmoq nuqtalari ketma-ketligi (ST-GCN turidagi) + qo'l atrofi videosi (X3D yoki VideoMAE).
- Sinflar: `pul berish`, `qo'l berib so'rashish`, `boshqa buyum`, `noaniq`.
- Yo'nalish (kim → kim).
- ONNX'ga eksport.

**Natija:** har sinf bo'yicha precision/recall, chalkashlik matritsasi.

Holat: rasm bo'yicha model (`train/hand_image.py`): kontakt atrofidan 3 kadr (oldin, payti, keyin) kanallar bo'yicha birlashtiriladi, kichik ResNet; sinflar `pul_berish`, `qol_berish`, `boshqa_buyum`, `hodisa_emas`; ma'lumot admin belgilagan rasmlar (bazadan). Natija: har sinf precision/recall/F1, chalkashlik matritsasi, macro F1; ONNX (`frames` -> `action`), `--register`. 2-bosqichda (`app/vision/handaction.py`) xuddi shu kesma bilan: qo'l kontakti `money_transfer` / `handshake` / `item_transfer` ga o'zgaradi yoki rad etiladi. Soxta ma'lumotda quvur boshidan oxirigacha sinaldi. Yo'nalish (kim -> kim) hozircha aniqlanmaydi. Qolgani: rasmlarni belgilab o'qitish.

## [~] T5.4 Re-ID qo'shimcha o'qitish
- Tanlangan re-ID modelini o'z kameralarimiz (umumiy ↔ kassa) juftliklarida o'qitish.

**Natija:** Rank-1 va to'g'ri bog'lanish ulushi (maqsad ≥85%).

Holat: asosiy model (Youtu ONNX) o'zgarmaydi, uning markazlangan vektori ustiga adapter o'qitiladi (`train/reid_adapter.py`, supervised contrastive, boshida aynan proyeksiya). Ma'lumot: bazadagi kiyim namunalari, bir sessiya = bir odam (`tools.build_datasets reid`, sessiya bo'yicha qotirilgan bo'linish). Baholash: so'rov umumiy kameradan, galereya kassa kameralaridan; Rank-1, mAP, to'g'ri bog'lanish ulushi (kassaga kelmagan odam bog'lanmasligi ham hisobga olinadi, chegara val to'plamida tanlanadi), adaptersiz natija bilan yonma-yon. Ish jarayonida `reid_adapter` reyestrda faol bo'lsa `AppearanceExtractor` uni qo'llaydi; bazadagi namunalar yangi fazo nomi bilan yoziladi (`youtu+adapter`), eski vektorlar bilan aralashmaydi. Soxta ma'lumotda (kamera siljishi bilan): Rank-1 0.71 -> 1.0. Qolgani: haqiqiy sessiyalar yig'ilgach o'qitish.

## [~] T5.5 Ishonch foizini kalibrlash
- Har model chiqishini kalibrlash (80% ≈ 80% to'g'ri).

**Natija:** kalibrovka grafigi.

Holat: `app/logic/confcal.py` (izotonik regressiya, kalibrovka grafigi jadvali va ECE), `tools/calibrate_confidence.py` (operator belgilaridan har hodisa turi uchun, `--save`), stol hodisalarida kalibrlangan ishonch yoziladi (xom qiymat `data.raw_confidence`). Sintetik testda xato 0.1 dan 0.05 dan pastga tushdi. Qolgani: haqiqiy belgilar bilan kalibrlash (har turga kamida 50).

## [x] T5.6 Model versiyalash va almashtirish
- Model fayllari versiya bilan; yangi model eski modeldan yomon bo'lmasa ishga tushadi.
- Qaysi hodisani qaysi model versiyasi aniqlagani saqlanadi.

**Natija:** modelni UI'siz, xizmatni qayta ishga tushirib almashtirish va orqaga qaytarish.

Holat: `app/vision/registry.py` va `tools/models.py` (`list`, `add` sha256 va sinov ko'rsatkichlari bilan, `activate` asosiy ko'rsatkich joriy modeldan yomon bo'lsa rad etadi, `--force`, `rollback`). Reyestr `models/registry.json` (lokal holat, repoga kirmaydi); bo'lmasa standart fayllar. `vision` faol versiyalarni ishga tushganda oladi (`fayl@sha12`) va stol hamda ishdan tashqari hodisalariga `data.models` sifatida yozadi. Testda tekshirilgan.
