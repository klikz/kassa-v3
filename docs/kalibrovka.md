# Kalibrovka holati (2026-11-29, chizma 10-versiya)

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
