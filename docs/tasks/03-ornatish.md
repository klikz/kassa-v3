# 3-bosqich: O'rnatish

Maqsad: haqiqiy kameralarni ulash, xonani kalibrlash va o'qitish uchun video yig'ish. Ish Ubuntu serverda (192.168.0.27), kameralar shu serverdan ko'rinadi.

## [x] T3.1 Kameralarga ulanish
| ID | IP | Vazifa |
|---|---|---|
| `cam-general` | 192.168.0.52 | Umumiy |
| `cam-k1-customer` | 192.168.0.24 | Mijoz yuzi |
| `cam-k1-cashier` | 192.168.0.21 | Kassirga qaratilgan, mijoz turgan joy asosan shu yerdan |

- `tools/probe_cameras.py`: Hikvision ISAPI orqali (ONVIF o'rniga) ishlab chiqaruvchi, model, RTSP yo'llari (asosiy va qo'shimcha oqim), o'lcham, kadr tezligi, kodek.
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

Holat (2026-11-29): ONVIF o'rniga Hikvision ISAPI ishlatildi (uchala kamera bir xil Hikvision, ISAPI to'liqroq: oqim, tasvir, vaqt, NTP, tarmoq). `app/capture/isapi.py` (o'qish va reja bilan solishtirish), `tools/probe_cameras.py` (ISAPI + ffprobe, natija `cameras.info` ga, `--report` markdown hisobot), `/cameras` da "Ma'lumotni yangilash" tugmasi va rejaga zid/tavsiya ro'yxati. Joriy holat: [docs/cameras/holat.md](../cameras/holat.md). Uchala kamera DS-2CD2183G2-LI (8 MP), proshivka V5.7.15.

## [~] T3.2 Kamera sozlamalari
- H.265, 25 fps, bitrate, WDR, ish vaqtida IR o'chiq (umumiy kamera rangli qolsin), NTP, qat'iy IP.
- Burchaklar rejaga moslanadi: kassir kamerasida mijoz turgan joy, stol va ikkala odamning qo'llari; mijoz kamerasida mijoz yuzi; umumiy kamerada eshik va butun tana.
- Kamera paroli standart bo'lsa, almashtirish tavsiya qilinadi (`.env` ham yangilanadi).

**Natija:** har kamera uchun namunaviy kadr va sozlamalar ro'yxati saqlanadi.

Holat:
- [x] `tools/configure_cameras.py`: standart holatda faqat reja; `--apply` bilan joriy XML zaxiraga olinadi (`--restore` bilan qaytariladi), faqat kerakli maydonlar o'zgartiriladi. Reja: hamma kameraga 25 kadr/s; umumiy kamera H.264 -> H.265; kassir kamerasi bitrate 6144 -> 8192 kbit/s; mijoz kamerasida SVC o'chiriladi; NTP shu serverga (192.168.0.27).
- [x] `--apply` bajarildi (2026-11-29, admin hisobi `.env` da): umumiy kamera H.265 8192 kbit/s; kassir kamerasi 8192 kbit/s; mijoz kamerasi 25 kadr/s, SVC o'chiq; GOP 2 s. Zaxiralar `data/camera_backups/`.
- [x] Apparat chegarasi: DS-2CD2183G2 3840x2160 da ko'pi bilan **20 kadr/s** beradi (25 faqat 2688x1520 va undan past). Umumiy va kassir kameralari 4K 20 kadr/s da qoldi; tekshiruv buni "tavsiya" deb ko'rsatadi. 4K (mayda buyum, pul) yoki 25 kadr/s (2688x1520) tanlovi foydalanuvchida.
- [x] Server lokal tarmoq uchun NTP server: `/etc/chrony/conf.d/kassa-lan.conf` (`allow 192.168.0.0/22`), ufw'da UDP 123 faqat lokal tarmoqqa ochiq. Uchala kameraning NTP serveri 192.168.0.27, 30 daqiqada bir. Natija: soat farqi 0.1-0.4 s (oldin mijoz kamerasi 836 s orqada edi).
- [ ] Mijoz kamerasi 2688x1520: 3840x2160 ga o'tkazish (yuz kattaroq), WDR (kadrda deraza bor) va umumiy kamerani ish vaqtida rangli qoldirish kunduzgi kadrni ko'rib hal qilinadi.
- [ ] Kassir kamerasi shlyuzi (192.168.1.1) uning /24 tarmog'ida emas; mijoz kamerasi niqobi /22, boshqalari /24. NTP lokal serverdan bo'lsa ta'sir qilmaydi, lekin tarmoqni bir xil qilish tavsiya.
- [ ] Burchaklarni tekshirish (joyida).

## [~] T3.3 Xona chizmasi va kalibrovka
- Haqiqiy o'lchamlar bilan chizma, kameralar joyi.
- Har kamera uchun pol va stol tekisligi kalibrovkasi.

**Natija:** kalibrovka xatosi ≤15 sm; bo'sh joylar ro'yxati.

Holat: foydalanuvchi chizma (6x6 m, eshik, 2 stol) va pol kalibrovkasini qildi; holat va qamrov [docs/kalibrovka.md](../kalibrovka.md). `tools/calib_overlay.py` bilan kadr ustida tekshiruv; 4 nuqtali kalibrovka xatosi endi "baholanmagan" deb ko'rsatiladi (oldin 0 sm ko'rinardi); qo'lda chizilgan zonalar avtomatikdan ustun. 2026-11-30: uch kamera birga moslandi (`tools/calibrate_room.py`), pol va stol tekisligi kalibrovkasi saqlandi, mustaqil nuqtalarda kameralararo farq median 5 sm. Qolgani: balandliklarni ruletka bilan tasdiqlash.

## [~] T3.4 Vaqt sinxronizatsiyasi
- RTCP vaqt belgilari, kameralar orasidagi kechikishni o'lchash va to'g'rilash.

**Natija:** kameralar orasidagi farq ≤40 ms (1 kadr).

Holat:
- [x] Kamera soatlari NTP orqali lokal serverga (T3.2), farq <0.5 s.
- [x] `tools/sync_check.py` + `app/logic/camsync.py`: xona chirog'i yoqilib-o'chirilganda har kamerada yorqinlik sakrashi topiladi va kadr kelgan vaqt bo'yicha solishtiriladi (RTCP o'rniga: `vision` aynan kelgan vaqtni ishlatadi). `--save` bilan har kamera kechikishi sozlamaga yoziladi, `vision` uni kadr vaqtidan ayiradi. Sintetik testda 120 ms va -30 ms kechikish 1 kadr aniqlikda topildi.
- [x] Kadr oralig'i tebranishi (jonli): umumiy 30 ms, kassir 24 ms.
- [ ] Joyida o'lchash: o'lchov paytida chiroqni 3-4 marta yoqib-o'chirish kerak.

## [~] T3.5 Video yig'ish
- 1–2 hafta yozuv (faqat sessiyalar: xonada odam bo'lgan vaqt), ish va ishdan tashqari vaqt.
- Yorug'lik (kun, kechqurun, IR) va odamlar soni bo'yicha xilma-xillik.

**Natija:** saqlangan yozuvlar va qisqa tavsif jadvali.

Holat:
- [x] Uzluksiz yozuv 2026-11-29 18:01 dan boshlandi (`app.capture.recorder`, 1 daqiqalik segmentlar, `data/recordings/<kamera>/`). Hozircha qo'lda ishga tushirilgan (systemd T7.2 da).
- [x] Hajm: xona bo'sh paytda jami ~6 Mbit/s (umumiy 3.6, kassir 1.3, mijoz 1.2), kuniga ~65 GB; odamlar bilan ko'proq. Disk tizim diski bilan umumiy (550 GB bo'sh), shuning uchun yozuv hajmi chegarasi qo'shildi: `max_recordings_gb` (standart 300 GB) va minimal bo'sh joy 10%; chegaraga yetganda eng eski segmentlar o'chiriladi. 300 GB ~4-5 kunlik yozuv: 1-2 hafta uchun alohida disk yoki muhim kunlarni ko'chirib olish kerak.
- [x] `tools/recordings_report.py`: kamera va kun bo'yicha soatlar, yozilgan vaqt, uzilishlar, hajm, yorug'lik (kunduz / kechqurun / IR), odamlar soni (`--people`), `--md` bilan markdown.
- [x] Uzluksiz yozuv o'chirildi (2026-11-30, foydalanuvchi talabi): recorder segmentlarni yozib turadi, lekin yopilgan segment xonada hech kim bo'lmagan vaqtga to'g'ri kelsa ~2 daqiqadan keyin o'chiriladi (`prune_idle`). "Odam bor" vaqti bazadan: sessiyalar, treklar (har qanday kamerada odam, kalibrovkasiz ham) va sahnalashtirilgan yozuvlar, oldin/keyin `session_margin_s` (standart 15 s, `/settings`). Odam kirgan paytning boshi ham saqlanadi. Hodisa va sahnalashtirilgan yozuv kliplari shu videodan kesiladi.
- [ ] 1-2 hafta yig'ish va jadval (`docs/recordings/jadval.md`).

## [~] T3.6 Sahnalashtirilgan yozuvlar
- Ssenariy ro'yxati va yozib olish vositasi `tools/` da.
- Har sinfga 200+ namuna: pul berish, qo'l berib so'rashish, boshqa narsa uzatish, yaqin turish, stoldan olish, stolga qo'yish; birga kirish, o'xshash kiyim.

**Natija:** har yozuv ssenariy nomi va vaqti bilan belgilangan.

Holat:
- [x] Ssenariylar ro'yxati (`app/logic/scenarios.py`): pul berish, qo'l berish, boshqa narsa, kontaktsiz yaqin turish, stoldan olish, stolga qo'yish, kassir tomonidan olish, birga kirish, o'xshash kiyim, qisqa chiqib qaytish; har biri o'qitish sinfiga bog'langan.
- [x] `/staged` sahifasi: ssenariyni bosib boshlash va to'xtatish (vaqt `staged_takes` jadvalida), har ssenariy bo'yicha 200 tagacha progress, xato yozuvni yaroqsiz deb belgilash, kliplarni kesish va ko'rish (har kameradan, ±1 s zaxira).
- [x] (2026-11-30, foydalanuvchi talabi) Qo'l ssenariylari 4 taga qisqartirildi: pul berish, qo'l berib so'rashish, boshqa narsa, yaqin turish. `/staged` da kameralarning doimiy jonli ko'rinishi; to'xtatilgach kliplar o'zi kesiladi va sahifada ko'riladi (H.264 nusxa, asl HEVC klip o'zgarmaydi).
- [x] `tools/staged_export.py`: kliplarni ommaviy kesish va `data/staged/manifest.csv` (belgilash muhiti uchun).
- [ ] Joyida yozib olish (har sinfga 200+).

## [~] T3.7 Model solishtirish
- `tools/benchmark`: odam detektori (RTMDet, D-FINE, RT-DETRv2, RF-DETR), poza (RTMPose, RTMO), barmoq (RTMW), re-ID (OSNet, OpenVINO), yuz.
- O'lchovlar: aniqlik, to'sib qolganda adashish, RTX 4090 dagi kadr tezligi.
- Har model litsenziyasi tekshiriladi.

**Natija:** solishtirish jadvali va tanlangan modellar ro'yxati.

Holat: `tools/benchmark.py` (o'rnatilgan modellar, paket o'lchamlari bo'yicha) -> [docs/modellar-tezlik.md](../modellar-tezlik.md): detektor paket 8 da 3.05 ms/kadr, poza 1.6 ms/odam, re-ID 0.52 ms/kesma. Nomzodlar va litsenziyalar: [docs/modellar.md](../modellar.md). Qolgani: nomzodlarni yuklab olish (ruxsat bilan) va belgilangan test to'plamida aniqlik solishtiruvi.
