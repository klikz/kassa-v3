# Kameralar holati (2026-11-29 17:51)

`tools/probe_cameras.py --report` bilan yaratilgan. Login, parol, seriya raqami va MAC kiritilmagan.

| Kamera | Model | Asosiy oqim | Qo'shimcha | Soat farqi | NTP |
|---|---|---|---|---|---|
| `cam-general` (192.168.0.52) | DS-2CD2183G2-LI V5.7.15 build 240201 | H.265 3840x2160 20.0 kadr/s, VBR 8192 kbit/s | h264 640x360 | -3.9 s | time.windows.com |
| `cam-k1-cashier` (192.168.0.21) | DS-2CD2183G2-LI V5.7.15 build 240201 | H.265 3840x2160 20.0 kadr/s, VBR 8192 kbit/s | h264 640x360 | -10.8 s | time.windows.com |
| `cam-k1-customer` (192.168.0.24) | DS-2CD2183G2-LI V5.7.15 build 240201 | H.265 2688x1520 25.0 kadr/s, VBR 6144 kbit/s | hevc 640x360 | -835.7 s | 216.239.35.4 |

## Rejaga nisbatan farqlar

### `cam-general`
- **tavsiya** `fps`: 20.0 -> 25. 3840x2160 da kamera ko'pi bilan 20 kadr/s beradi; 25 uchun 2688x1520 kerak
- **kerak** `clock_offset_s`: -3.9 -> 0. Kamera soati 4 s orqada; NTP serverni lokal serverga (Ubuntu) qaratish kerak
- **tavsiya** `ircut`: auto -> ish vaqtida rangli. Umumiy kamera kiyim rangi uchun ish vaqtida rangli rejimda qolsin

### `cam-k1-cashier`
- **tavsiya** `fps`: 20.0 -> 25. 3840x2160 da kamera ko'pi bilan 20 kadr/s beradi; 25 uchun 2688x1520 kerak
- **kerak** `clock_offset_s`: -10.8 -> 0. Kamera soati 11 s orqada; NTP serverni lokal serverga (Ubuntu) qaratish kerak
- **tavsiya** `gateway`: 192.168.1.1 -> shu tarmoqdagi manzil. Shlyuz 192.168.0.21/255.255.255.0 tarmog'ida emas: NTP/internet ishlamasligi mumkin
- **tavsiya** `wdr`: o'chiq -> yoqilgan. Kadrda deraza bor: yorug' fonda yuz va qo'l qorayib qolmasin (kunduzgi kadrni ko'rib hal qilinadi)

### `cam-k1-customer`
- **tavsiya** `resolution`: 2688x1520 -> 3840x2160. Yuz kattaroq, lekin 4K da 20 kadr/s
- **kerak** `clock_offset_s`: -835.7 -> 0. Kamera soati 836 s orqada; NTP serverni lokal serverga (Ubuntu) qaratish kerak
- **tavsiya** `ntp_interval_min`: 1440 -> 30. NTP sinxronizatsiyasi tez-tez bo'lsin
- **tavsiya** `wdr`: o'chiq -> yoqilgan. Kadrda deraza bor: yorug' fonda yuz va qo'l qorayib qolmasin (kunduzgi kadrni ko'rib hal qilinadi)
