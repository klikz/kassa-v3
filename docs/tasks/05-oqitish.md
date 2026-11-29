# 5-bosqich: O'qitish

Maqsad: o'z videomizda modellarni o'qitib, pul va qo'l harakatlarini aniq ajratish. O'qitish RTX 4090 serverda, ma'lumot tashqariga chiqmaydi.

## [~] T5.1 Belgilash muhiti
- Label Studio `uv` bilan alohida muhitda.
- Belgilash yo'riqnomasi: sinflar, chegaraviy holatlar.
- Yozuvlardan namunalarni avtomatik kesib yuklash (`tools/`).

**Natija:** belgilangan to'plam train/val/test ga bo'lingan, test to'plami qotirilgan.

Holat: `deploy/labelstudio.sh` (Label Studio alohida uv muhitida, faqat 127.0.0.1, kliplar mahalliy fayl sifatida), yo'riqnoma [docs/belgilash.md](../belgilash.md), `tools/label_prep.py`: sahnalashtirilgan yozuvlar (ssenariy sinfi taklif sifatida) va belgilangan hodisalar kliplaridan Label Studio vazifalari, belgilash konfiguratsiyasi, guruh bo'yicha 70/15/15 bo'linish `split.json` da qotiriladi. Qolgani: Label Studio'ni o'rnatish (yuklab olish, ruxsat bilan) va belgilash.

## [ ] T5.2 Pul va buyum detektori
- Sinflar: pul, hujjat, telefon, boshqa.
- Stol zonasi ≈1280 px kesimida o'qitish; nomzodlar 3-bosqich solishtiruvidan.
- Ikki kamera natijasini birlashtirish.

**Natija:** test to'plamida mAP va kichik obyektlar bo'yicha natija.

## [ ] T5.3 Qo'l harakati klassifikatori
- Ikki oqim: barmoq nuqtalari ketma-ketligi (ST-GCN turidagi) + qo'l atrofi videosi (X3D yoki VideoMAE).
- Sinflar: `pul berish`, `qo'l berib so'rashish`, `boshqa buyum`, `noaniq`.
- Yo'nalish (kim → kim).
- ONNX'ga eksport.

**Natija:** har sinf bo'yicha precision/recall, chalkashlik matritsasi.

## [ ] T5.4 Re-ID qo'shimcha o'qitish
- Tanlangan re-ID modelini o'z kameralarimiz (umumiy ↔ kassa) juftliklarida o'qitish.

**Natija:** Rank-1 va to'g'ri bog'lanish ulushi (maqsad ≥85%).

## [~] T5.5 Ishonch foizini kalibrlash
- Har model chiqishini kalibrlash (80% ≈ 80% to'g'ri).

**Natija:** kalibrovka grafigi.

Holat: `app/logic/confcal.py` (izotonik regressiya, kalibrovka grafigi jadvali va ECE), `tools/calibrate_confidence.py` (operator belgilaridan har hodisa turi uchun, `--save`), stol hodisalarida kalibrlangan ishonch yoziladi (xom qiymat `data.raw_confidence`). Sintetik testda xato 0.1 dan 0.05 dan pastga tushdi. Qolgani: haqiqiy belgilar bilan kalibrlash (har turga kamida 50).

## [x] T5.6 Model versiyalash va almashtirish
- Model fayllari versiya bilan; yangi model eski modeldan yomon bo'lmasa ishga tushadi.
- Qaysi hodisani qaysi model versiyasi aniqlagani saqlanadi.

**Natija:** modelni UI'siz, xizmatni qayta ishga tushirib almashtirish va orqaga qaytarish.

Holat: `app/vision/registry.py` va `tools/models.py` (`list`, `add` sha256 va sinov ko'rsatkichlari bilan, `activate` asosiy ko'rsatkich joriy modeldan yomon bo'lsa rad etadi, `--force`, `rollback`). Reyestr `models/registry.json` (lokal holat, repoga kirmaydi); bo'lmasa standart fayllar. `vision` faol versiyalarni ishga tushganda oladi (`fayl@sha12`) va stol hamda ishdan tashqari hodisalariga `data.models` sifatida yozadi. Testda tekshirilgan.
