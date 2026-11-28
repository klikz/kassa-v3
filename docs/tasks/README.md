# Kassa v2: amalga oshirish tasklari

To'liq reja: [../REJA.md](../REJA.md). Bu papkada reja bosqichlarga va bajariladigan tasklarga bo'lingan.

## Bosqichlar
| # | Fayl | Bosqich | Kameralar kerakmi | Bog'liq |
|---|---|---|---|---|
| 1 | [01-asos.md](01-asos.md) | Asos: loyiha, DB, auth, web panel karkasi, xona chizmasi | Yo'q (video fayl bilan) | — |
| 2 | [02-sessiya-va-nazorat.md](02-sessiya-va-nazorat.md) | Kuzatuv, yuz, kiyim, sessiyalar, jadval, Telegram | Yo'q (video fayl bilan) | 1 |
| 3 | [03-ornatish.md](03-ornatish.md) | Kameralarni ulash, kalibrovka, video yig'ish, model solishtirish | Ha | 1, 2 |
| 4 | [04-stol-hodisalari.md](04-stol-hodisalari.md) | Stoldan olish, qo'l kontakti, ikki bosqichli tekshiruv | Ha (yozuvlar) | 2, 3 |
| 5 | [05-oqitish.md](05-oqitish.md) | Belgilash, pul detektori, qo'l harakati modeli, re-ID | Ha (yozuvlar) | 3, 4 |
| 6 | [06-ovozsiz-rejim.md](06-ovozsiz-rejim.md) | Ovozsiz rejim, chegaralarni sozlash, aniqlik hisoboti | Ha | 4, 5 |
| 7 | [07-ishga-tushirish.md](07-ishga-tushirish.md) | Ubuntu'ga o'rnatish, systemd, zaxira, qabul sinovlari | Ha | 6 |

1–2-bosqichlar kamerasiz, yozib olingan video va veb-kamera bilan qilinadi. 3-bosqichdan boshlab ish Ubuntu serverda, kameralar tarmog'ida bajariladi.

## Kameralar (1-kassa)
| ID | Kamera | IP |
|---|---|---|
| `cam-general` | Umumiy | 192.168.0.52 |
| `cam-k1-customer` | Mijoz yuzi | 192.168.0.24 |
| `cam-k1-cashier` | Kassirga qaratilgan (mijoz turgan joy asosan shu yerdan ko'rinadi) | 192.168.0.24 — aniqlanishi kerak |

Login va parol faqat serverdagi `.env` da saqlanadi, repoga kiritilmaydi.

## Task formati
Har task: **ID**, maqsad, qilinadigan ishlar, natija (qabul mezoni), bog'liqlik. Holat belgilari:
- `[ ]` boshlanmagan
- `[~]` jarayonda
- `[x]` bajarildi

Task bajarilganda shu yerda va bosqich faylida belgisi yangilanadi.

## Umumiy holat
| Bosqich | Tasklar | Bajarildi |
|---|---|---|
| 1. Asos | 12 | 0 |
| 2. Sessiya va nazorat | 12 | 0 |
| 3. O'rnatish | 7 | 0 |
| 4. Stol hodisalari | 5 | 0 |
| 5. O'qitish | 6 | 0 |
| 6. Ovozsiz rejim | 4 | 0 |
| 7. Ishga tushirish | 7 | 0 |
