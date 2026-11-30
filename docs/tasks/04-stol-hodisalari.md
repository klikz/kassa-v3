# 4-bosqich: Stol hodisalari (qoidalar)

Hammasi stol kalibrovkasidan avtomatik hosil bo'ladigan zonalar (`desk`, `desk_divider`, `cashier_side`, `customer_side`) ustida ishlaydi; zonalar bo'lmasa bosqich o'chiq.

Maqsad: o'qitilgan modellarsiz, qoidalar asosida stol hodisalarini aniqlash. 3-bosqich yozuvlarida sinab boriladi.

**Baholash vositasi** (barcha T4 natijalari uchun): `tools/eval_desk.py` + `app/logic/deskeval.py`. Sahnalashtirilgan yozuvlar paytida `vision` jonli ishlaydi; vosita har yozuv ssenariysidan kutilgan hodisani oladi (pul/qo'l/hujjat/telefon -> qo'l kontakti va uning turi: pul berdi / so'rashdi / boshqa narsa, `near_no_contact` -> hodisa yo'q, `desk_take`, `desk_put`, `desk_cross`) va har tur bo'yicha recall, precision, 1-bosqich -> 2-bosqich soxta hodisalar kamayishi, yo'qotilgan to'g'ri hodisalar va qo'l egasi aniqligini hisoblaydi. `uv run python -m tools.eval_desk --days 14 --md docs/qabul/stol.md`. Sintetik testlar bor.

## [~] T4.1 Qo'l egasini aniqlash
- Bilak → tirsak → yelka → tana bog'lanishi.
- Qo'l stolning qaysi tomonidan kirgani (stol tekisligi kalibrovkasi).
- Mijoz qo'llari uchun asosiy manba kassir kamerasi (mijoz yon tomondan yaxshi ko'rinadi), mijoz kamerasi qo'shimcha.
- Manbalar kelishmasa NOANIQ.

**Natija:** sahnalashtirilgan yozuvlarda qo'l egasi to'g'ri aniqlangan ulushi o'lchanadi.

Holat: `app/logic/desk.py`. Qo'l faqat bilak-tirsak-yelka zanjiri ishonchli va uzunliklar mos bo'lsa hisobga olinadi; odam roli tanasi (son, bo'lmasa yelka) kassir yoki mijoz tomonida turishidan, yoki yuz bo'yicha xodim; qo'l stol o'rta chizig'iga nisbatan qaysi tomonda. Har kassa kamerasi alohida, ikkala kamera hodisalari birlashtiriladi, rollar kelishmasa NOANIQ. Testlar bor. Qolgani: sahnalashtirilgan yozuvlarda (T3.6) `tools/eval_desk.py` bilan o'lchash ("Qo'l egasi" jadvali).

## [~] T4.2 Mijoz stoldan oldi / stolga qo'ydi
- Ikkala kassa kamerasida stol yuzasini qo'l kirishidan oldin va keyin solishtirish.
- Buyum yo'qolgan va qo'lda paydo bo'lgan → "olish" hodisasi, kim olgani bilan.
- Bir kamerada to'silsa ikkinchisi.
- Begona (xodim emas) olsa Telegram.

**Natija:** "stoldan olish" ssenariylarida precision/recall.

Holat: faqat kirgan odam (mijoz) harakati kuzatiladi (2026-11-30, foydalanuvchi talabi): stol yuzasi qo'llar kirishidan oldin va qo'llar ketib 0.6 s o'tgach solishtiriladi; o'zgargan joyda qirralar kamaygan bo'lsa `desk_take` (oldi), ko'paygan bo'lsa `desk_put` (qo'ydi, yangi hodisa turi). Kim qilgani: oxirgi 3 s ichida shu joyga eng yaqin qo'l egasi; kassir tomonidagi odam yoki yuz bo'yicha xodim bo'lsa, yoki qo'l egasi topilmasa hodisa yozilmaydi. Telegram'ga ikkalasi ham (chat sozlamasida tanlansa). Testlar bor. Qolgani: ssenariylarda precision/recall (`tools/eval_desk.py`, vosita tayyor).

## [~] T4.3 Qo'l kontakti
- Ikki odam qo'llari stol tekisligida yaqinlashsa "qo'l kontakti" hodisasi, ikkala ko'rinishdan klip.
- Model tayyor bo'lguncha turi aniqlanmaydi.

**Natija:** pul berish va qo'l siqish ssenariylarining hammasi "qo'l kontakti" sifatida topiladi.

Holat: ikki odamning qo'llari stol ustida yelka enining 0.6 qismidan yaqin, 0.3 s davomida bo'lsa hodisa (turi aniqlanmaydi), juftlik bo'yicha 3 s cheklov; ikkala kassa kamerasidan klip (segment yopilgach kesiladi). Qolgani: ssenariylarda tekshirish (`tools/eval_desk.py`, vosita tayyor).

## [~] T4.4 Kassir tomoniga o'tish
- Mijoz kassir tomonidagi buyumni olsa yoki chizmadagi chiziqdan o'tsa, yuqori darajali hodisa.

**Natija:** ssenariy bo'yicha sinov.

Holat: mijoz qo'li stol o'rta chizig'idan kassir tomoniga kadr enining 4% idan ko'p 0.2 s davomida o'tsa yoki mijoz deb ko'rilgan odam kassir tomoni zonasiga kirsa, yuqori darajali (3) hodisa. Qolgani: ssenariy bo'yicha sinov (`tools/eval_desk.py`, vosita tayyor).

## [~] T4.5 Ikki bosqichli tekshiruv
- Shubhali hodisada oxirgi 5 soniyalik to'liq o'lchamli kadrlar xotirada saqlanadi.
- Og'irroq model bilan qayta tekshirib, hodisani tasdiqlash, o'zgartirish yoki bekor qilish; ikkala natija saqlanadi.

**Natija:** soxta hodisalar ulushi qancha kamaygani o'lchanadi.

Holat: `app/vision/deskstage.py`. Har kassa kamerasining oxirgi 5 s kadrlari xotirada (JPEG, 1280 px, 10 kadr/s) va qo'llar holati bilan. Hodisa `pending` yoziladi, fon oqimida `Verifier` qayta tekshiradi (hozir `consistency-v1`: shart oynadagi kadrlarning yarmidan ko'pida bajarilganmi; T5.3 modeli shu interfeysga ulanadi); natija `stage2_result` da, holat `confirmed`/`rejected`, 1-bosqich ishonchi ham saqlanadi. Telegram faqat tasdiqlanganda. Qo'l harakati modeli (T5.3) va pul detektori (T5.2) shu interfeysga ulandi (`app/vision/handaction.py`, reyestrda faol bo'lsa avtomatik): qo'l kontakti `money_transfer` / `handshake` / `item_transfer` ga o'zgaradi (holat `changed`, asl tur `stage2_result.stage1_type` da, Telegram'da yo'nalish), "uzatish yo'q" bo'lsa rad etiladi. Qolgani: soxta hodisalar kamayishini o'lchash (`tools/eval_desk.py` "Soxta kamaydi" ustuni).
