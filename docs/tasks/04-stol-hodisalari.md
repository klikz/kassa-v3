# 4-bosqich: Stol hodisalari (qoidalar)

> **kassa-v3:** bu fayldagi dvigatel (`app/vision/deskstage.py`, `app/logic/desk.py`) kassa-v2 niki va
> bu repoda yo'q. O'rnida cv_grok dvigateli (`app/desk/`). Tarix va o'lchovlar uchun saqlangan.

Hammasi stol kalibrovkasidan avtomatik hosil bo'ladigan zonalar (`desk`, `desk_divider`, `cashier_side`, `customer_side`) ustida ishlaydi; zonalar bo'lmasa bosqich o'chiq.

Maqsad: o'qitilgan modellarsiz, qoidalar asosida stol hodisalarini aniqlash. 3-bosqich yozuvlarida sinab boriladi.

**Baholash vositasi** (barcha T4 natijalari uchun): `tools/eval_desk.py` + `app/logic/deskeval.py`. Sahnalashtirilgan yozuvlar paytida `vision` jonli ishlaydi; vosita har yozuv ssenariysidan kutilgan hodisani oladi (pul/qo'l/boshqa narsa -> qo'l kontakti va uning turi: pul berdi / so'rashdi / boshqa narsa, `near_no_contact` -> hodisa yo'q, `desk_take`, `desk_put`, `desk_cross`) va har tur bo'yicha recall, precision, 1-bosqich -> 2-bosqich soxta hodisalar kamayishi, yo'qotilgan to'g'ri hodisalar va qo'l egasi aniqligini hisoblaydi. `uv run python -m tools.eval_desk --days 14 --md docs/qabul/stol.md`. Sintetik testlar bor.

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

Holat: faqat kirgan odam (mijoz) harakati kuzatiladi (2026-11-30, foydalanuvchi talabi). Stol kataklari o'rganilgan fon bilan tuzilma bo'yicha solishtiriladi (`app/logic/deskwatch.py`, cv_grok `desk_watch.py` asosida): yorug'lik va IR almashuvi hodisa bermaydi, qo'l va tana ostidagi kataklar hisobga olinmaydi, 300 s tegilmagan narsa fonga qo'shiladi, stolning 30% dan ko'pi birdan o'zgarsa fon qaytadan o'rganiladi. O'zgarish `take_settle_s` (1 s) turg'un tursa: tuzilma ko'paygan bo'lsa `desk_put`, kamaygan bo'lsa (stolda turgan narsa) `desk_take`; qo'yilgan joy fonga qaytsa `desk_take`, kassir qo'ygan narsani mijoz olsa `data.passed_from = cashier`. Kim qilgani: o'zgarishdan oldingi 3 s ichida shu bog'langan kataklar ustidagi oxirgi qo'l; kassir, xodim, roli noma'lum, egasiz yoki ko'rilgan vaqtining kamida yarmida kassir tomonida bo'lgan trek bo'lsa hodisa yozilmaydi. Pol xaritasida to'piqlar faqat kamida bitta son ko'ringanda ishlatiladi (aks holda o'tirgan kassir mijoz tomonga tushardi). Testlar bor. Qolgani: ssenariylarda precision/recall (`tools/eval_desk.py`, vosita tayyor).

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

Holat: `app/vision/deskstage.py`. Har kassa kamerasining oxirgi 5 s kadrlari xotirada (JPEG, 1280 px, 10 kadr/s) va qo'llar holati bilan. Hodisa `pending` yoziladi, fon oqimida `Verifier` qayta tekshiradi (hozir `consistency-v1`: shart oynadagi kadrlarning yarmidan ko'pida bajarilganmi; T5.3 modeli shu interfeysga ulanadi); natija `stage2_result` da, holat `confirmed`/`rejected`, 1-bosqich ishonchi ham saqlanadi. Telegram faqat tasdiqlanganda. Qo'l harakati modeli (T5.3) va pul detektori (T5.2) shu interfeysga ulandi (`app/vision/handaction.py`, reyestrda faol bo'lsa avtomatik): qo'l kontakti `money_transfer` / `handshake` / `item_transfer` ga o'zgaradi (holat `changed`, asl tur `stage2_result.stage1_type` da, Telegram'da yo'nalish), "uzatish yo'q" bo'lsa rad etiladi. Ikki kamera (cv_grok qoidalari, `app/logic/desk.py`): bir hodisaning ikki kassa kamerasidagi ko'rinishlari boshi yoki oxiri 1 s ichida bo'lsa birlashadi (`group_views`, `combine`); ikkinchi kamera 4 s gacha kutiladi, keyin hodisa bitta kamera bilan yoziladi. Bitta kamera ko'rgan qo'l kontaktini, ikkinchi kamera o'sha payt mijoz va boshqa odam qo'llarini kamida 5 kadrda ko'rgan-u ular yelka enidan yaqinlashmagan bo'lsa, 2-bosqich burchak aldovi deb rad etadi (`angle_only`). Telegram ro'yxatida kassir tomoniga o'tish faqat ikki kamera ko'rganda. Qolgani: soxta hodisalar kamayishini o'lchash (`tools/eval_desk.py` "Soxta kamaydi" ustuni).

### Qayta ko'rib chiqish (S390 bo'yicha, 2026-11-30)
Sessiya S390: mijoz kirdi, kassir bilan qo'l berib so'rashdi, stolga qo'lini qo'ydi, hech narsa
olmadi. Tizim 14 ta hodisa yozdi (stoldan olish ×4, kassir tomoniga o'tish ×5, ...), qo'l berish
esa rad etildi. Sabablar va tuzatishlar:
- **Qo'l kontakti uchrashuv tugagach yoziladi** (`contact_gap_s`, uzoq bo'lsa `contact_max_s`):
  ilgari 0.3 s da yozilardi, 2-bosqich esa shu 0.3 s ichidagi kadrlarni sanab rad etardi.
  Bilaklar haqiqatan tekkan bo'lsa (`handmotion.touched`) kadrlar ulushi kam bo'lsa ham tasdiqlanadi.
- **Qo'l berib so'rashish** (`handmotion.greeting`, o'qitilgan og'irliklar bo'lmaguncha):
  o'ng qo'l o'ng qo'lga, bilaklar tegib, 0.5–6 s ushlab turilgan va silkitilgan yoki mijoz
  kelganiga 30 s bo'lmagan. Hodisa `handshake` bo'ladi, sessiya ochiladi va Telegram sessiya
  xabarida "🤝 Qo'l berib ko'rishish" (rasmi bilan) chiqadi; kassir ham shu hodisadan aniqlanadi.
- **Kassir tomoniga o'tish**: qo'l tortilgach yoziladi; chegaradan tashqari kassir yarmining
  `cross_ratio` (50%) qismiga yetishi va `cross_min_s` (0.4 s) turishi kerak; shu orada kassir
  qo'li bilan kontakt bo'lsa (qo'l berish, uzatish) o'tish yozilmaydi. Tana qoidasi faqat kamida
  `customer_min_s` mijoz deb ko'rilgan trekka.
- **Stoldan olish/qo'yish**: mijoz ramkasi (o'lchamining 20% iga kengaytirilgan, yo'qolsa 1 s eslab
  turiladi) ostidagi kataklar u ketmaguncha hal qilinmaydi (o'tib ketayotgan odamning boshi narsa emas); bir kamerada bir odamning bir turdagi bo'lak-bo'lak
  hodisalari 2 s ichida bittaga qo'shiladi (`merge_into`).
- **Kameraga juda yaqin odam** (`max_person_area`, kadrning 35% idan katta) qo'l qoidalariga
  kirmaydi: kassir kamera oldida kurtka kiyganda ~14 ta soxta hodisa chiqqan edi.
  Kassir tomonida tanasi bilan turgani esa, agar yuzidan begona deb tanilgan bo'lsa, baribir hodisa.
- 2-bosqich natijasi logga yoziladi (`2-bosqich: tur -> hukm`).

### Aniqlikni oshirish (2026-11-30, ikkinchi qism)

- **O'lchov**: `tools/replay_check.py` + `app/logic/replaycheck.py`. Oynalar `data/replay/`
  da (kameralar sinxron qayta kodlangan klip). `vision --events-out` har hodisani 2-bosqichdan
  keyin JSONL ga yozadi; manbalar modellar yuklangandan keyin ishga tushadi (fayl boshi
  yo'qolmaydi), tugaganda kutilayotgan hodisalar yoziladi. DB testlari uchun `kassa_test`.
- **Sessiya bog'lanishi**: trek sessiyadan ajralganda `session` ma'lumoti o'chiriladi (S390
  hodisasi eskirgan trek orqali yopilgan S384 ga yozilgan edi); sessiya tugaganidan keyingi
  hodisa unga bog'lanmaydi; xodimga sessiya ochilmaydi, yozilgani xodim ekani ma'lum bo'lganda
  o'chiriladi (hodisalari boshqa nomzodga). Eskilari: `tools/cleanup_staff_sessions.py`.
- **Rol**: pol xaritasidan (`floorplan.desk_side`, trekda `floor.desk`); xodim har doim kassir.
  Kassirning stoldan chiqishi hodisa emas.
- **Ehtimoliy xodim**: `app/logic/staffhint.py`, `/api/persons/staff-suggestions`, `/staff`.
- **Qo'l harakati og'irliklari**: 92 namuna, aniqlik 72%, qo'l berishni 50% to'g'ri
  ajratadi: saqlanmadi (qoida yaxshiroq). O'z hodisalarimizdan belgilangan namuna kerak.
  Pul detektori uchun 4500 stol kesimi `data/labeling/money/` da belgilashga tayyor.
- **Olish/qo'yish yo'nalishi**: `deskwatch.direction_score` (yoyilish + qirralar), ikki kamera
  kelishmasa kataklar bilan tortilgan baho, 2-bosqichda oldin/keyin kesimlari (aniq teskari
  bo'lsa tur almashadi), aniqlanmasa xabarda belgi.
- **Kassir tomoniga o'tish 2-bosqichi**: qo'l yetgan joy (`reach`) atrofida narsa yo'qolgan
  bo'lsa `item_taken` (kadrlar ulushi kam bo'lsa ham tasdiq, xabarda ko'rsatiladi).
- **Tana bo'yicha o'tish**: pol xaritasida joyi ma'lum bo'lsa mijoz tanasi kassir tomonida deb
  faqat pol bo'yicha olinadi (`floor.desk.side == "cashier"`, stol chetidan
  `body_edge_m` = 0 m dan nariroqda). Kadrdagi son/yelka stolga suyangan mijozda istiqbol
  tufayli kassir tomoniga tushardi. Hodisada `body_by`: `floor` yoki `frame`.
- **`vision --dry-run`**: "commit"da bekor qilingan sessiyaga ishora qilgan hodisa endi
  yoziladi (havola tozalanadi); oldin FK xatosi bilan yo'qolardi.

### Qayta o'ynatish o'lchovi (2026-12-01)

| O'lchov | Topildi | Soxta | Precision | Recall | F1 |
|---|---|---|---|---|---|
| birinchi (dry-run xatosi bilan) | 0/8 | 1 | 0% | 0% | 0.00 |
| dry-run tuzatilgach | 2/8 | 9 | 18% | 25% | 0.21 |
| tana bo'yicha o'tish pol bilan | 2/8 | 1 | 67% | 25% | 0.36 |

- s390: qo'l berib ko'rishish topildi; qolgan soxta hodisa — 5–10 s dagi "qo'yish" (mijoz
  soyasi stolga tushgan).
- w1508: kutilgan hodisalarning ko'pi Mehmon #16 ning kassir joyidagi harakati (kompaniya
  formasida). U xodim bo'lsa bu hodisalar kutilmasligi kerak — oyna kutilganlari shunga qarab
  yangilanadi.

### Kassir mijoz bilan almashib ketishi (2026-12-01)

W1508 dagi #1434–#1441 hodisalari "Mehmon #16" nomida edi, lekin trek 49 (mijoz kamerasi)
kassirning o'zi: pol xaritasida u Kassa 1 ning umumiy treki g87 ga to'g'ri qo'shilgan, yuz
bazasi ham toza (#16 namunalarining kassirga o'xshashligi 0.02–0.19). Xato sessiya
bosqichida: kassir kozok kiyayotganda treki uzildi, yangi trek yaqinda treki uzilgan mijoz
sessiyasiga JOY (faqat joy, 0.40) bilan qo'shildi. Tuzatish (`app/logic/sessions.py`):

- xodim treki (`TrackState.staff`) mijoz sessiyasiga hech qachon qo'shilmaydi, sessiya ochmaydi;
  oldin joy yoki kiyim bo'yicha qo'shilgan bo'lsa ajratiladi (sessiya egasi o'zgarmaydi), sessiyani
  o'zi ochgan bo'lsa (eshikdan kirib yuzi keyin tanilgan) sessiya yopiladi;
- stol ortidagi trek (`behind_desk`: pol xaritasida kassir tomonida, stol chetidan nari) mijoz
  sessiyasiga faqat yuz bilan qo'shiladi.

W1508 kutilganlaridan #1434–#1441 olib tashlandi (faqat #1433 qoldi).
