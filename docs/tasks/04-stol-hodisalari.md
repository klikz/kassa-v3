# 4-bosqich: Stol hodisalari (qoidalar)

Maqsad: o'qitilgan modellarsiz, qoidalar asosida stol hodisalarini aniqlash. 3-bosqich yozuvlarida sinab boriladi.

## [ ] T4.1 Qo'l egasini aniqlash
- Bilak → tirsak → yelka → tana bog'lanishi.
- Qo'l stolning qaysi tomonidan kirgani (stol tekisligi kalibrovkasi).
- Mijoz qo'llari uchun asosiy manba kassir kamerasi (mijoz yon tomondan yaxshi ko'rinadi), mijoz kamerasi qo'shimcha.
- Manbalar kelishmasa NOANIQ.

**Natija:** sahnalashtirilgan yozuvlarda qo'l egasi to'g'ri aniqlangan ulushi o'lchanadi.

## [ ] T4.2 Stoldan narsa olish
- Ikkala kassa kamerasida stol yuzasini qo'l kirishidan oldin va keyin solishtirish.
- Buyum yo'qolgan va qo'lda paydo bo'lgan → "olish" hodisasi, kim olgani bilan.
- Bir kamerada to'silsa ikkinchisi.
- Begona (xodim emas) olsa Telegram.

**Natija:** "stoldan olish" ssenariylarida precision/recall.

## [ ] T4.3 Qo'l kontakti
- Ikki odam qo'llari stol tekisligida yaqinlashsa "qo'l kontakti" hodisasi, ikkala ko'rinishdan klip.
- Model tayyor bo'lguncha turi aniqlanmaydi.

**Natija:** pul berish va qo'l siqish ssenariylarining hammasi "qo'l kontakti" sifatida topiladi.

## [ ] T4.4 Kassir tomoniga o'tish
- Mijoz kassir tomonidagi buyumni olsa yoki chizmadagi chiziqdan o'tsa, yuqori darajali hodisa.

**Natija:** ssenariy bo'yicha sinov.

## [ ] T4.5 Ikki bosqichli tekshiruv
- Shubhali hodisada oxirgi 5 soniyalik to'liq o'lchamli kadrlar xotirada saqlanadi.
- Og'irroq model bilan qayta tekshirib, hodisani tasdiqlash, o'zgartirish yoki bekor qilish; ikkala natija saqlanadi.

**Natija:** soxta hodisalar ulushi qancha kamaygani o'lchanadi.
