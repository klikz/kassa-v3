# Kameralar holati (2026-11-29 17:32)

`tools/probe_cameras.py --report` bilan yaratilgan. Login, parol, seriya raqami va MAC kiritilmagan.

| Kamera | Model | Asosiy oqim | Qo'shimcha | Soat farqi | NTP |
|---|---|---|---|---|---|
| `cam-general` (192.168.0.52) | DS-2CD2183G2-LI V5.7.15 build 240201 | H.264 3840x2160 20.0 kadr/s, VBR 12288 kbit/s | h264 640x360 | -3.4 s | time.windows.com |
| `cam-k1-cashier` (192.168.0.21) | DS-2CD2183G2-LI V5.7.15 build 240201 | H.265 3840x2160 20.0 kadr/s, VBR 6144 kbit/s | h264 640x360 | -10.6 s | time.windows.com |
| `cam-k1-customer` (192.168.0.24) | DS-2CD2183G2-LI V5.7.15 build 240201 | H.265 2688x1520 20.0 kadr/s, VBR 6144 kbit/s | hevc 640x360 | -835.5 s | 216.239.35.4 |

## Rejaga nisbatan farqlar

### `cam-general`
- **kerak** `fps`: 20.0 -> 25. Kassa kameralari 25 kadr/s (qo'l harakati uchun)
- **kerak** `codec`: H.264 -> H.265. H.265: bir xil sifatda ~2 baravar kam joy
- **kerak** `clock_offset_s`: -3.4 -> 0. Kamera soati 3 s orqada; NTP serverni lokal serverga (Ubuntu) qaratish kerak
- **tavsiya** `ircut`: auto -> ish vaqtida rangli. Umumiy kamera kiyim rangi uchun ish vaqtida rangli rejimda qolsin

### `cam-k1-cashier`
- **kerak** `fps`: 20.0 -> 25. Kassa kameralari 25 kadr/s (qo'l harakati uchun)
- **kerak** `bitrate_kbps`: 6144 -> 8192. Mayda buyum va pul uchun bitrate yetarli bo'lsin
- **kerak** `clock_offset_s`: -10.6 -> 0. Kamera soati 11 s orqada; NTP serverni lokal serverga (Ubuntu) qaratish kerak
- **tavsiya** `gateway`: 192.168.1.1 -> shu tarmoqdagi manzil. Shlyuz 192.168.0.21/255.255.255.0 tarmog'ida emas: NTP/internet ishlamasligi mumkin
- **tavsiya** `wdr`: o'chiq -> yoqilgan. Kadrda deraza bor: yorug' fonda yuz va qo'l qorayib qolmasin (kunduzgi kadrni ko'rib hal qilinadi)

### `cam-k1-customer`
- **kerak** `fps`: 20.0 -> 25. Kassa kameralari 25 kadr/s (qo'l harakati uchun)
- **tavsiya** `resolution`: 2688x1520 -> 3840x2160. Mijoz yuzi kattaroq chiqadi (kamera 8 MP)
- **kerak** `svc`: True -> False. SVC kadrlarni tashlab yuborishi mumkin
- **kerak** `clock_offset_s`: -835.5 -> 0. Kamera soati 836 s orqada; NTP serverni lokal serverga (Ubuntu) qaratish kerak
- **tavsiya** `ntp_interval_min`: 1440 -> 30. NTP sinxronizatsiyasi tez-tez bo'lsin
- **tavsiya** `wdr`: o'chiq -> yoqilgan. Kadrda deraza bor: yorug' fonda yuz va qo'l qorayib qolmasin (kunduzgi kadrni ko'rib hal qilinadi)
