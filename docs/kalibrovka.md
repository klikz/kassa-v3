# Kalibrovka holati (2026-12-01, chizma 34-versiya)

**v31 hodisasi.** 30-noyabr 12:09 da chizma brauzerda oldindan (v28 da) ochilgan sahifadan
saqlandi va kalibrovkadan chiqqan stollar hamda kamera burchaklari eski qiymatlarga qaytdi
(1-stol ~0.85 m siljidi). Homografiyalar o'zgarmagan edi, lekin stol tomoni (kassir/mijoz),
sessiyalardagi "stol ortida" va mijoz kamerasidagi stol chizmasi noto'g'ri stoldan hisoblandi.
v33-v34: v30 dagi stollar, kameralar va eshik (chuqurligi 0.8) tiklandi, oldingi holat
`data/calib_check/backup-v32.json` da. Endi chizma faqat tahrir boshlangan versiya hali faol
bo'lsa saqlanadi (`base_version`), aks holda 409 va "oxirgi versiyani yuklash" tugmasi.

**Kamera modeli chizmada.** `cameras[].model` (`camerapose.Pose`: joy, balandlik, yaw, pitch, roll,
ko'rish burchagi, linza egriligi k1) `tools.calibrate_room` dan yoziladi. Pol xaritasi
(`app/vision/floor.py`) shu modeldan foydalanadi: linza egriligi tuzatiladi (homografiya qoldig'i
chetlarda 8-24 sm edi) va nuqta istalgan balandlikdagi tekislikka o'tkaziladi. Model pol
kalibrovkasiga zid bo'lsa (median farq > 15 sm, masalan kalibrovka panelda qayta qilingan)
homografiya ishlatiladi. Kadr ustida tekshirish: `uv run python -m tools.pose_overlay <kamera>`
(poza berilmasa chizmadagi model).

**Oyog'i ko'rinmagan odamning joyi** (`body_point`). To'piqlar ko'rinsa - pol. Aks holda son
(yoki yelka) o'rtasi o'z balandligidagi tekislikka: o'tirgan (son 0.52, yelka 1.08 m) - kutish
joyida yoki o'tirgan farazi stolning kassir tomoniga tushsa, aks holda tik turgan (0.92 / 1.42 m).
Oldin oyoq "son + 1.7 x tors" yoki ramka pastidan taxmin qilinardi: o'tirgan kassirni uch kamera
0.9 m gacha har xil joyga qo'yardi va ular bitta umumiy trekka birlashmasdi (yuzdan olingan ism
boshqa kameralarga o'tmasdi). Jonli kadrda yangi usul bilan farq ~0.25 m.

## 2026-11-30, chizma 29-versiya

Uch kamera birga moslandi: `uv run python -m tools.calibrate_room fit data/calib_check/landmarks.json
--fit-heights` (bazaga tegmaydi), `apply ... --user <admin>` saqlaydi. Xona 5.3 x 6.4 m va kamera
joyi o'lchangan deb olindi; balandliklar kadrlardan hisoblandi (chizmadagi 2.1 m kadrlarga zid:
stol 49 sm chiqardi): umumiy 2.53, mijoz 2.28, kassir 2.67 m (stol 0.75 m deb olinganda; ruletka
bilan tasdiqlanmagan).

| O'lchov | Natija |
|---|---|
| Moslashga kirmagan 2 buyum, 6 kamera juftligi | farq median 5 sm, maks 7 sm |
| Moslashdagi 79 belgi | median 5 sm, 90% 19 sm |
| Homografiya (linza egriligi qoldig'i) | o'rtacha 3-5 sm, chetlarda 8-17 sm |

Panelda ko'rinadigan 3-6 sm xato modeldan olingan nuqtalardan hisoblanadi; haqiqiy aniqlik
yuqoridagi jadvalda. Kamera surilsa yoki mebel joyi o'zgarsa `landmarks.json` ni yangilab qayta
moslang. Stol zonalari qo'lda chizilgani avtomatikdan ustun. Mijoz kamerasida kutish zonasi faqat
divan balandligigacha (pastroqda tik turgan mijoz bilan ajratib bo'lmaydi).

## Oldingi holat (2026-11-29, 10-versiya)

Tekshirish: `uv run python -m tools.calib_overlay` -> `data/calib_check/<kamera>.jpg` (jonli kadr
ustida 1 m to'r, xona chegarasi, eshik, stollar va zonalar). To'r pol chiziqlariga, eshik zonasi
haqiqiy eshikka mos tushsa kalibrovka to'g'ri.

| Kamera | Pol nuqtalari | Xato | Holat |
|---|---|---|---|
| `cam-general` | 4 | baholanmagan | Eshik zonasi haqiqiy eshikka mos tushadi. Xatoni bilish uchun kamida 5 nuqta kerak (oldingi 10 nuqtali versiyada 35 sm edi) |
| `cam-k1-cashier` | 8 | 23 sm | Maqsad ≤15 sm: nuqtalarni aniqroq o'lchab yoki qo'shib qayta kalibrlash tavsiya |
| `cam-k1-customer` | 4 | baholanmagan | Kamida 5 nuqta kerak |

**Stol tekisligi kalibrovkasi yo'q.** Avtomatik stol zonalari pol balandligida hisoblanadi va
haqiqiy stol yuzasidan siljigan (kassa kameralarida aniq ko'rinadi). Qo'lda chizilgan stol
zonalari haqiqiy stolga mos, stol hodisalari ularni ishlatadi (qo'lda chizilgan zona avtomatikdan
ustun; stol o'rta chizig'i qo'lda chizilgan to'rtburchakdan hisoblanadi). Stol kalibrovkasi
qilinsa (`/floorplan` -> kalibrovka -> stol tekisligi, stol yuzasidagi 4-6 nuqta) avtomatik
zonalar ham to'g'rilanadi.

## Qamrov (chizma bo'yicha, 25 sm katakda)
- Ko'rinmaydigan joy: 5.2%, faqat bitta kamera ko'radigan joy: 14.1%.
- Kameralar ulushi: umumiy 81%, kassir 84%, mijoz 72%.
- Bo'sh joy: x 0-2.5 m, y 4.75-6 m (1.7 m², 2-kassa stoli atrofi). 2-kassa uchun kassa
  kameralari ulanganda yopiladi.

## Sinov
`uv run python -m app.vision.main --dry-run --duration 60 --report`: haqiqiy kalibrovka bilan
barcha bosqichlar ishladi (bazaga hech narsa yozilmaydi). Mijoz kamerasi ulanmadi: kamera
oqimlar chegarasida (453 Not Enough Bandwidth) — unga boshqa dastur (cv_grok) ham ulangan.
