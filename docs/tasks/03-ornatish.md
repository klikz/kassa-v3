# 3-bosqich: O'rnatish

Maqsad: haqiqiy kameralarni ulash, xonani kalibrlash va o'qitish uchun video yig'ish. Ish Ubuntu serverda, kameralar tarmog'ida bajariladi (kameralar hozirgi ishlab chiqish kompyuteridan ko'rinmaydi).

## [ ] T3.1 Kameralarga ulanish
| ID | IP | Vazifa |
|---|---|---|
| `cam-general` | 192.168.0.52 | Umumiy |
| `cam-k1-customer` | 192.168.0.24 | Mijoz yuzi |
| `cam-k1-cashier` | 192.168.0.21 | Kassirga qaratilgan, mijoz turgan joy asosan shu yerdan |

- `tools/probe_cameras.py`: ONVIF orqali ishlab chiqaruvchi, model, RTSP yo'llari (asosiy va qo'shimcha oqim), o'lcham, kadr tezligi, kodek.
- Login/parol `.env` dan (`CAMERA_USER`, `CAMERA_PASSWORD`), repoga kiritilmaydi.

**Natija:** uchala kameradan kadr olinadi, ma'lumotlari `/cameras` da.

**Dastlabki tekshiruv (2026-11-28, T1.4 davomida):** uchala kamera Ubuntu serverdan ko'rinadi, Hikvision (portlar 80/554/8000), RTSP yo'li `/Streaming/Channels/101` (asosiy) va `102` (qo'shimcha), NVDEC orqali kadr olinadi.

| ID | Asosiy oqim | Qo'shimcha oqim | Rejaga nisbatan |
|---|---|---|---|
| `cam-general` | H.264, 3840x2160, 20 fps | H.264, 640x360 | H.265 va 25 fps ga o'tkazish kerak |
| `cam-k1-customer` | H.265, 2688x1520, ~20–25 fps | H.265, 640x360 | 25 fps ga qotirish kerak |
| `cam-k1-cashier` | H.265, 3840x2160, 20 fps | H.264, 640x360 | 25 fps kerak |

- Mijoz kamerasining soati boshqalardan **~14 daqiqa orqada** edi: NTP yoqilishi shart (T3.2, T3.4).
- Kassir kamerasining 4K H.265 oqimi ~1.5 Mbit/s (T1.5 sinovi): mayda buyum va pul uchun past bo'lishi mumkin, bitrate'ni oshirish (masalan 6–8 Mbit/s, smart codec o'chiq) T3.2 da ko'riladi.

## [ ] T3.2 Kamera sozlamalari
- H.265, 25 fps, bitrate, WDR, ish vaqtida IR o'chiq (umumiy kamera rangli qolsin), NTP, qat'iy IP.
- Burchaklar rejaga moslanadi: kassir kamerasida mijoz turgan joy, stol va ikkala odamning qo'llari; mijoz kamerasida mijoz yuzi; umumiy kamerada eshik va butun tana.
- Kamera paroli standart bo'lsa, almashtirish tavsiya qilinadi (`.env` ham yangilanadi).

**Natija:** har kamera uchun namunaviy kadr va sozlamalar ro'yxati saqlanadi.

## [ ] T3.3 Xona chizmasi va kalibrovka
- Haqiqiy o'lchamlar bilan chizma, kameralar joyi.
- Har kamera uchun pol va stol tekisligi kalibrovkasi.

**Natija:** kalibrovka xatosi ≤15 sm; bo'sh joylar ro'yxati.

## [ ] T3.4 Vaqt sinxronizatsiyasi
- RTCP vaqt belgilari, kameralar orasidagi kechikishni o'lchash va to'g'rilash.

**Natija:** kameralar orasidagi farq ≤40 ms (1 kadr).

## [ ] T3.5 Video yig'ish
- 1–2 hafta uzluksiz yozuv, ish va ishdan tashqari vaqt.
- Yorug'lik (kun, kechqurun, IR) va odamlar soni bo'yicha xilma-xillik.

**Natija:** saqlangan yozuvlar va qisqa tavsif jadvali.

## [ ] T3.6 Sahnalashtirilgan yozuvlar
- Ssenariy ro'yxati va yozib olish vositasi `tools/` da.
- Har sinfga 200+ namuna: pul berish (bir dona, dasta, buklangan), qo'l berib so'rashish, hujjat/telefon berish, yaqin turish, stoldan olish, stolga qo'yish; birga kirish, o'xshash kiyim.

**Natija:** har yozuv ssenariy nomi va vaqti bilan belgilangan.

## [ ] T3.7 Model solishtirish
- `tools/benchmark`: odam detektori (RTMDet, D-FINE, RT-DETRv2, RF-DETR), poza (RTMPose, RTMO), barmoq (RTMW), re-ID (OSNet, OpenVINO), yuz.
- O'lchovlar: aniqlik, to'sib qolganda adashish, RTX 4090 dagi kadr tezligi.
- Har model litsenziyasi tekshiriladi.

**Natija:** solishtirish jadvali va tanlangan modellar ro'yxati.
