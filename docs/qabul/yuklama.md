# Yuklama sinovi (2026-11-29 18:35)

Videolar: p25_cam-k1-customer.mkv, p25_cam-k1-cashier.mkv, p25_cam-general.mkv; tahlil kadri eni 1920; har sinov 40 s; barcha bosqichlar (detektor, poza, yuz, kiyim, jonli kadr).

| Oqim | O'rtacha kadr/s (min-max) | Kechikish max, ms | Tashlangan | Detektor ms | Poza ms | Yuz ms | Kiyim ms | GPU max | GPU xotira | Harorat |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 24.2-24.3 | 16 | 87 / 2910 | 5.5 | 3.7 | 0.6 | 0.3 | 59.0% | 11.9 GB | 38.0°C |
| 5 | 22.8-23.8 | 72 | 293 / 4697 | 14.4 | 9.6 | 2.6 | 1.3 | 57.0% | 13.0 GB | 41.0°C |
| 7 | 15.6-15.8 | 71 | 2613 / 4391 | 28.5 | 17.9 | 8.1 | 3.8 | 58.0% | 14.1 GB | 45.0°C |

## Xulosa
- Videolarda (kechagi kunduzgi suratlardan, 25 kadr/s, har kadrda 1 odam) barcha bosqichlar ishladi; kechikish ≤72 ms (talab ≤200 ms).
- 3 oqim (hozirgi kameralar): ~24.2 kadr/s, tashlangan ~3% (fayl manbasi real vaqtda o'qilganda ham shuncha) — talabga mos.
- 5 oqim: ~23 kadr/s; 7 oqim: ~16 kadr/s. GPU yuklamasi ~58%: cheklov GPU emas, Python'dagi ketma-ket sikl (kadrlarni tayyorlash, NMS, kuzatuv). 7 oqim uchun siklni bosqichlarga bo'lish (dekodlash/detektor/kuzatuv alohida oqimlarda) yoki umumiy kamera tahlilini kamroq kadr tezligida qilish kerak.
- Optimallashtirish: detektor paketi dinamik qilindi (bir chaqiriqda barcha kameralar; natija bir xil), poza uchun faqat kesmalar RGB ga o'tkaziladi, letterbox parallel. 7 oqim: 12.8 -> 15.7 kadr/s.
- Qabul mezonlari (kirish/chiqish ≥95%, ishdan tashqari ≥95%, qo'l hodisalari ≥80%) haqiqiy kalibrovka va sahnalashtirilgan yozuvlardan keyin o'lchanadi; 24 soatlik uzluksiz sinov xizmatlar systemd'ga o'rnatilgach.
