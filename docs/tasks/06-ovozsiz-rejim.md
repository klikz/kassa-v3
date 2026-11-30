# 6-bosqich: Ovozsiz rejim va sozlash

Maqsad: Telegram o'chiq holda tizimni real sharoitda ishlatib, chegaralarni sozlash.

## [~] T6.1 Ovozsiz rejim
- Kamida 2 hafta: hodisalar faqat yoziladi, Telegram o'chiq.
- Operator har hodisani "to'g'ri / noto'g'ri" belgilaydi.

**Natija:** belgilangan hodisalar to'plami.

Holat: `/settings` da ovozsiz rejim (Telegram'ga hech narsa ketmaydi), bunda yozilgan hodisalar `silent` belgisi bilan; `/events` da to'g'ri/noto'g'ri belgilash va belgilanmaganlar filtri, bosh sahifada belgilanmaganlar soni. Qolgani: 2 hafta ishlatish.

## [x] T6.2 Chegaralarni sozlash
- Har kamera va har hodisa turi uchun alohida chegara.
- Sozlash vositasi: chegara o'zgarsa precision/recall qanday o'zgarishini ko'rsatadi.

**Natija:** tanlangan chegaralar va kutilgan aniqlik.

Holat: `/accuracy` da chegara vositasi: hodisa turi va kamera tanlanadi, chegara o'zgarsa qolgan hodisalarning to'g'ri ulushi va saqlanadigan to'g'ri hodisalar ulushi grafigi (jadval ko'rinishi ham), tavsiya (to'g'ri hodisalarning 90% i saqlanib, to'g'ri ulush eng yuqori). Chegaralar har tur va kamera uchun alohida (`*` umumiy); stol hodisalarida chegaradan past hodisa `rejected` va xabar yuborilmaydi. Haqiqiy chegaralar 2 haftalik belgilardan keyin tanlanadi.

## [~] T6.3 Doimiy o'qitish halqasi
- "Noto'g'ri" belgilangan hodisalar qiyin namuna sifatida o'qitish to'plamiga.

**Natija:** qayta o'qitilgan model test to'plamida eski modeldan yomon emas.

Holat: har qo'l kontakti (rad etilganlari ham) rasm sifatida `/labeling` ga avtomatik tushadi, admin belgisi bilan qiyin namunalar o'qitishga kiradi (`train.hand_image`); yangi model `tools.models activate` bilan faqat qotirilgan test to'plamidagi ko'rsatkichi yomon bo'lmasa faollashadi. O'qitish skriptlari tayyor (`train/`, T5.2-T5.4); qayta o'qitilgan model `--register`, keyin `tools.models activate`. Qolgani: ma'lumot yig'ilgach o'qitish.

## [x] T6.4 Aniqlik hisoboti
- `/accuracy`: har hodisa turi va kamera bo'yicha operator tasdiqlagan ulush, haftalik dinamika.
- Keskin pasaysa ogohlantirish.

**Natija:** hisobot sahifasi ishlaydi, pasayish ogohlantirishi sinovda keladi.

Holat: `/accuracy`: tur va kamera bo'yicha belgilangan va to'g'ri ulush, haftalik ustunlar, pasayish belgisi. Oxirgi hafta oldingi 4 hafta o'rtachasidan 15 foiz punktdan ko'p past bo'lsa (kamida 10 belgi) sahifada ogohlantirish va `notifier` soatda bir tekshirib Telegram'ga bir marta xabar yuboradi. Testda tekshirilgan.
