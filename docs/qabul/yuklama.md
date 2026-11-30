# Yuklama sinovi (T7.6)

`tools/loadtest.py`: `vision` N ta video oqim bilan, barcha bosqichlar (detektor, poza, yuz, kiyim,
jonli kadr), bazasiz (`--no-db`). Videolar kunduzgi suratlardan yasalgan 25 kadr/s (har kadrda
odam bor), tahlil kadri eni 1920, har sinov 40 s, RTX 4090.

## Uch oqimli sikl (2026-11-29 22:43, hozirgi standart)
Kadr yig'ish va detektor, poza, kuzatuv va qolgan bosqichlar alohida oqimlarda, ular orasida
1 o'rinli navbat (`app/vision/main.py`, `Pipeline.run(pipelined=True)`).

| Oqim | O'rtacha kadr/s (min-max) | Kechikish max, ms | Tashlangan | Detektor ms | Poza ms | Yuz ms | Kiyim ms | GPU max | GPU xotira | Harorat |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 25.0-25.0 | 9 | 5 / 2999 | 5.3 | 3.5 | 0.6 | 0.3 | 58.0% | 6.8 GB | 36.0°C |
| 5 | 24.9-25.0 | 128 | 13 / 4995 | 7.1 | 4.7 | 0.9 | 0.4 | 64.0% | 7.7 GB | 42.0°C |
| 7 | 24.9-24.9 | 132 | 44 / 6965 | 10.0 | 7.9 | 1.6 | 0.8 | 69.0% | 8.7 GB | 46.0°C |

## Bir oqimli sikl (solishtirish uchun, `--serial`)
| Oqim | O'rtacha kadr/s (min-max) | Kechikish max, ms | Tashlangan | Detektor ms | Poza ms | Yuz ms | Kiyim ms | GPU max | GPU xotira | Harorat |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 24.9-24.9 | 16 | 9 / 2994 | 5.2 | 3.3 | 0.5 | 0.2 | 47.0% | 5.9 GB | 38.0°C |
| 7 | 20.0-20.2 | 82 | 1367 / 5638 | 23.8 | 14.3 | 5.5 | 2.1 | 51.0% | 7.8 GB | 41.0°C |

Oraliq variant (kadr yig'ish + detektor + poza bitta oqimda, kuzatuv alohida): 7 oqimda
21.1-21.6 kadr/s, tashlangan 1025 / 5980.

## Xulosa
- 7 oqim: 20.1 -> **24.9 kadr/s**, tashlangan kadrlar 24% -> 0.6%, kechikish ≤132 ms (talab
  ≤200 ms). Talab (hamma kamera 25 kadr/s, 7 oqimga kengayish) bajarildi.
- Bir oqimli siklda cheklov GPU emas, ketma-ketlik edi: kadr tayyorlash (letterbox), detektor,
  poza va kuzatuv navbat bilan. ONNX Runtime va OpenCV GIL'ni bo'shatadi, shuning uchun
  bosqichlar ustma-ust ishlaydi. Kechikish 1-2 siklga ortadi (navbatlar).
- 3 oqim (hozirgi kameralar): ikkala rejimda ~25 kadr/s; uch oqimli rejimda kechikish kamroq.
- Bo'sh xona videosida (odam yo'q) ikkala rejim ham 7 oqimda ~20 kadr/s (manba 20 kadr/s).

## Qolgani
- 24 soat uzluksiz ishlash (xizmatlar systemd'ga o'rnatilgach).
- O'qitish va tahlil bir vaqtda: `train.*` skriptlari ishlayotganda kadr tushishi o'lchanadi.
- Qabul mezonlari (kirish/chiqish ≥95%, ishdan tashqari ≥95%, qo'l hodisalari ≥80%) haqiqiy
  kalibrovka va sahnalashtirilgan yozuvlardan keyin; qo'l hodisalari `tools/eval_desk.py` bilan.
