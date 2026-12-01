# Kassa nazorati: qo'llanma

Tizim kassa xonasidagi kameralar orqali kim kirib-chiqqanini, kassa stolidagi harakatlarni va
ishdan tashqari vaqtda xonada odam bo'lishini kuzatadi, hodisalarni yozadi va Telegram'ga
xabar beradi. Panel brauzerda ochiladi: `http://<server IP>:8800` (HTTPS yoqilgan bo'lsa
`https://<server IP>`).

## 1. Rollar
| Rol | Nima qila oladi |
|---|---|
| **Admin** | Hammasi: kameralar, chizma, kalibrovka, jadval, xodimlar, sozlamalar, hodisalarni belgilash, foydalanuvchilar |
| **Kuzatuvchi** | Barcha sahifalarni faqat ko'radi: hech narsani o'zgartira, belgilay yoki yozib ola olmaydi |

Har bir o'zgarish **Amallar jurnali** (`/audit`) ga yoziladi: kim, qachon, nimani o'zgartirdi.

## 2. Kuzatuvchi uchun
- **Boshqaruv paneli** (`/`): ochiq sessiyalar, bugungi sessiyalar, noaniq sessiyalar,
  belgilanmagan hodisalar, kameralar va server holati. Qizil ogohlantirishlar (disk kam, kamera
  to'xtagan, standart parol) adminga xabar berilishi kerak.
- **Jonli kuzatuv** (`/live`): har kamera tasviri. Ramka rangi odam qanday tanilganini bildiradi:
  yashil — yuz, ko'k — kiyim, kulrang — kuzatuv, sariq — noaniq, `SESSIYA` — ism sessiyadan olingan, `POL` — ism boshqa
  kamerada yuzdan tanilgan va xona chizmasida shu joyda turgan odamdan o'tgan (yonida boshqa odam
  bo'lsa o'tmaydi), `TANA` — xodim yuzi ko'rinmasa ham tanasi (kiyimi) bo'yicha ushlab turilgan
  (pastda "Kassir kuzatuvi"). Bir kamerada bir ism faqat bir
  odamda bo'ladi; dalil yetarli bo'lmasa ism qo'yilmaydi. Yozuv `Ali · S12 · KIYIM 87%`:
  ism, sessiya raqami (sessiya ochilgan bo'lsa), usul va ishonch. O'ngda xona chizmasi va hozir ko'rinayotganlar.
- **Kutish joyi**: kutib o'tiruvchilar uchun `/cameras` → **Zonalar** da "Kutish joyi" zonasini
  chizing (joy ko'rinadigan har kamerada; kassir va mijoz joyi kirmasin). Zonada o'tirgan odam
  yuzidan tanilsa ismi "Kutmoqda" bilan ko'rinadi, lekin unga sessiya ochilmaydi, yangi mehmon
  yaratilmaydi va stol hodisalariga kirmaydi. Hisob tananing pastki qismi bo'yicha, 3 s dan
  keyin. Ishdan tashqari ogohlantirish o'zgarmaydi.
- **E'tiborsiz joy**: kameraga tushadigan ekranlar (kamera tasvirini ko'rsatuvchi televizor,
  monitor), oyna va shisha javon uchun `/cameras` → **Zonalar** da "E'tiborsiz joy" zonasini
  chizing. U yerdagi "odam" (ekrandagi tasvir yoki aks) umuman aniqlanmaydi: kuzatuv, yuz va kiyim
  bo'yicha tanish, sessiya, stol hodisalari va ishdan tashqari nazorat unga qaramaydi; kamera
  salomatligi (surilish, qotish, to'silish) ham zona ichidagi o'zgarishni hisobga olmaydi. Odam
  ramkasining 60% dan ko'pi zonada va oyog'i ham zonada bo'lsa olib tashlanadi, shuning uchun
  zona oldida turgan haqiqiy odam (oyog'i zonadan tashqarida) aniqlanaveradi. Zonani faqat
  ekran yoki oyna ustiga, polni qo'shmay chizing. O'zgarish vision'ga 1 daqiqada o'tadi.
- **Yuz bo'yicha tanish**: har kadr alohida baholanadi; odam kamida 3 ta aniq kadr bir shaxsga
  "ovoz" berganda tanildi deyiladi. Hech kimga o'xshamagan 5 ta sifatli (old tomondan) kadrdan
  keyin yangi "Mehmon #N" ochiladi; kimgadir o'xshab tursa-yu, aniq bo'lmasa kutiladi (noto'g'ri
  ism qo'yilmaydi). Kassirlarni xodimlar sahifasida rasm bilan ro'yxatdan o'tkazing: kassir
  joyida o'tirgan notanish odam uchun alohida yengil qoida yo'q ("Kassir joyi" zonasi yuz
  tanishga ta'sir qilmaydi). Bir kamerada tanilgan odam boshqa trekka berilmaydi.
- **Kassir kuzatuvi**: xodim (rol mehmon emas) yuzidan bir marta tanilgach, uning kamera trekiga
  "qulflanadi" va yuzini burib, engashib yoki orqasi bilan tursa ham ismi (`TANA`) saqlanadi.
  Trek uzilsa (to'silish, o'rnidan turish), 30 s ichida o'sha joy yaqinida paydo bo'lgan va
  kiyimi mos odam yana o'sha xodim deb olinadi. Boshqa kameralarda (masalan, mijoz kamerasi
  kassirni orqadan ko'radi) ism xona chizmasi orqali o'tadi. Xodim kiyimi yuz bilan tanilgan
  paytlarda eslab qolinadi (48 soat); kun boshida yuz ko'rinmasa ham kassir tomonida kiyimi
  bitta xodimga aniq mos kelgan odam 2 s dan keyin tanilishi mumkin. Qulf faqat trekda boshqa
  odam yuzi chiqsa, yuz qarori bekor qilinsa yoki trekdagi kiyim 3 marta ketma-ket xodimnikiga
  o'xshamasa (trek boshqa odamga o'tib ketgan) ochiladi. Sozlamalar: `staff` kaliti.
- **Sessiya mijozi**: sessiyadagi treklar yuz bo'yicha tanilgan shaxsiga ovoz beradi; mijoz eng
  ko'p ovozli shaxs. Trekda boshqa odamning yuzi chiqsa (masalan chiqib ketgan mijoz o'rniga
  kelgan yangi odam) trek sessiyadan ajratiladi va yangi odamga alohida sessiya ochiladi.
- **Sessiyalar** (`/sessions`): hodisali tashriflar. Xonaga kirib shunday chiqib ketgan odamga
  sessiya **ochilmaydi**, xabar ketmaydi va videosi saqlanmaydi. Sessiya tizim tasdiqlagan
  birinchi hodisada ochiladi: kassir bilan oldi-berdi yoki qo'l berib ko'rishish, stoldan olish,
  stolga qo'yish, kassir tomoniga o'tish, ish vaqtidan tashqari xodim bo'lmagan odam (5 s). Rad
  etilgan hodisa va xodimning o'zi sessiya ochmaydi. Sessiya birinchi hodisadan 10 s oldin
  boshlanadi (kirgan paytidan erta emas) va odam chiqqanda tugaydi. Xona o'rtasidagi uzilishlar
  mavjud sessiyaga ulanadi, bir shaxsda bitta ochiq sessiya bo'ladi. Sessiya sahifasida vaqt
  chizig'i: qaysi kamerada qaysi usul bilan tanildi, kiyim namunalari, hodisalar, qachon va
  qanday chiqdi. **Noaniq** belgisi: tizim ikki odamni ajrata olmagan (masalan bir xil kiyim yoki
  birga kirib keyin ajralgan) — nomzodlar ko'rsatiladi.
- **Qo'l berib ko'rishish**: kassir bilan o'ng qo'l o'ng qo'lga, bir necha soniya ushlab
  so'rashish (silkitib yoki mijoz kelgan zahoti) alohida hodisa: Telegram sessiya xabarida
  "🤝 Qo'l berib ko'rishish" bo'lib chiqadi. Qo'l berish uchun cho'zilgan qo'l "kassir tomoniga
  o'tish" hisoblanmaydi, stol yonidan o'tib ketgan odamning tanasi "stoldan olish" emas.
- **Kassir va mijoz kimligi** xona chizmasidagi joydan aniqlanadi: odam kassa stolining qaysi
  tomonida turibdi (barcha kameralarda bir xil). Xodim deb tanilgan odam stoldan chiqib mijoz
  tomonida yursa ham kassir hisoblanadi: uning harakati hodisa bermaydi, unga sessiya ochilmaydi.
  Kassirning stol tashqarisiga chiqishi alohida hodisa emas.
- **Stoldan olish yoki qo'yish** yo'nalishi ikki kamera va oldin/keyin rasmlari bilan
  tekshiriladi; aniqlanmasa xabarda "olindimi yoki qo'yildimi, aniq emas" deb yoziladi.
  **Kassir tomoniga o'tishda** mijoz qo'li yetgan joyda narsa yo'qolgan bo'lsa, xabarda
  "❗ Kassir tomonidan narsa olingan" chiqadi (bitta kamera ko'rgan bo'lsa ham).
- **Hodisalar** (`/events`): turi, vaqti, kim, sessiya, ishonch, rasm va klip. Filtrlar manzil
  qatorida saqlanadi: havolani yuborsangiz, o'sha ko'rinish ochiladi.

## 3. Admin uchun

### 3.1. Birinchi kirish
`admin` / `admin123` bilan kiring va **parolni darhol almashtiring** (Profil). Keyin
`/users` da kerakli foydalanuvchilarni yarating.

### 3.2. Kameralar (`/cameras`)
- Kamera IP manzili, roli (umumiy / mijoz yuzi / kassirga qaratilgan) va kassa raqami.
- Login va parol **faqat serverdagi `.env` faylida** (`CAMERA_USER`, `CAMERA_PASSWORD`, yoki
  kameraga xos `CAM_<ID>_USER` / `CAM_<ID>_PASSWORD`), panelda ko'rsatilmaydi.
- "Ma'lumotni yangilash": kamera modeli, oqimlar, soat farqi va rejaga zid sozlamalar ro'yxati.
- Kamera sozlamalarini rejaga keltirish (25 kadr/s, H.265, bitrate, NTP):
  `uv run python -m tools.configure_cameras` (reja), `--apply` (bajarish; avval zaxira olinadi).
  Buning uchun `.env` da kamera administrator hisobi kerak.

### 3.3. Xona chizmasi va kalibrovka (`/floorplan`)
1. Xona o'lchamlari (metrda), eshiklar, stollar (kassir qaysi tomonda), ustunlar, kameralar joyi.
2. Har kamera uchun **pol** kalibrovkasi: kadrda polda belgilangan kamida 4 ta (yaxshisi 5-6 ta)
   nuqta va chizmadagi joyi. Xato ≤15 sm bo'lishi kerak.
3. Kassa kameralari uchun **stol** kalibrovkasi (stol yuzasidagi nuqtalar).
4. Kalibrovkadan keyin kamera zonalari (eshik, stol, kassir va mijoz tomoni) avtomatik hosil
   bo'ladi (`/cameras/<id>/zones`). Kerak bo'lsa qo'lda tuzating.

Kalibrovkasiz: odamlar kuzatiladi va tanib boriladi, lekin sessiyalar (kirish/chiqish), xona
chizmasidagi joy va stol hodisalari hisoblanmaydi.

### 3.4. Xodimlar (`/staff`)
Xodim shaxslar bazasidan tanlanadi: **Xodim qo'shish** ni bosing, rasmiga qarab shaxsni
(odatda "Mehmon #N") tanlang, ism va rol bering. Uning yuzlari, sessiya va hodisalari o'zida
qoladi. Ro'yxatda yo'q bo'lsa, xodim kamera oldiga chiqsin: tizim uni o'zi qo'shadi. Bitta odam
bir necha marta ochilgan bo'lsa, xodim sahifasida birlashtiring. So'ng yuzini
**kamida 5 rakursda** ro'yxatga oling:
old, chap, o'ng, yuqoridan (ko'zoynak taqsa, u bilan ham). Rasm yuklash yoki "Kameradan olish":
xodim kameraga yaqin turadi va har bosishda boshini boshqa tomonga buradi. Ish vaqtida xodim
deb tanilgan odamning stoldan olishi yoki qo'yishi kuzatilmaydi (faqat kassirdan boshqa odam
harakati yoziladi). Ishdan tashqari vaqtda esa xodimning harakati ham, o'zi ko'ringani ham
yoziladi va Telegramga yuboriladi.

**Kassir bo'lishi mumkin**: oxirgi 7 kunda kassa stolining kassir tomonida jami 10 daqiqadan
ko'p turgan, lekin hali "Mehmon" deb turgan shaxslar sahifa tepasida ko'rsatiladi. Xodim bo'lsa
**Xodim qilish** ni bosing. Tizim o'zi hech kimni xodim qilmaydi.

### 3.5. Shaxslar (`/persons`)
Notanish odam yuzi birinchi ko'rilganda "Mehmon #N" ochiladi. Bir odam ikki marta ochilgan
bo'lsa, ikkalasini belgilab **Birlashtirish**: yuzlar, sessiyalar va hodisalar bitta shaxsga
o'tadi. **O'chirish**: yuz ma'lumotlari butunlay o'chadi, sessiyalar tarix uchun qoladi.

### 3.6. Ish jadvali (`/schedule`)
Hafta kunlari bo'yicha ish soatlari, bayramlar va ko'chirilgan ish kunlari. Jadvaldan tashqarida
xonada odam ko'rinsa (3 s uzluksiz yoki ikki kamerada) hodisa yoziladi va 5 s dan keyin har
odam haqida Telegram ogohlantirish ketadi, xodim bo'lsa ham (xabarda kimligi ko'rinadi). Xodim
deb tanilmagan odamga sessiya ochiladi: tugagach uning zanjiri (rasmlar, video) ham yuboriladi.
Shu vaqtdagi stol va qo'l hodisalari, kassirning o'zinikini ham, hammasi yoziladi va yuboriladi.

### 3.7. Telegram (`/settings`)
1. @BotFather'dan bot yarating, tokenni "Telegram bot" bo'limiga kiriting (saqlangandan keyin
   ko'rsatilmaydi).
2. Botni kerakli guruhga qo'shing — guruh ro'yxatda nomi bilan paydo bo'ladi. **Ruxsat bering**:
   ruxsat bitta, chatga barcha xabarlar (sessiyalar, hodisalar, kamera ogohlantirishlari) rasm va
   videolari bilan keladi.
3. "Panel manzili" kiritilsa, xabarda "Panelda ochish" havolasi bo'ladi.
4. **Ovozsiz rejim**: hodisalar yoziladi, lekin xabar yuborilmaydi (sozlash davri uchun).

### 3.8. Hodisalarni belgilash va aniqlik
Har hodisa sahifasida **To'g'ri / Noto'g'ri** belgilang (izoh bilan). Noto'g'ri odamga yozilgan
hodisani boshqa sessiyaga ko'chirish mumkin. **Aniqlik** (`/accuracy`) sahifasi shu belgilardan
tuziladi: hodisa turi va kamera bo'yicha to'g'ri ulush, haftalik dinamika. Aniqlik keskin
pasaysa Telegram'ga xabar keladi. Shu sahifada **chegara** sozlanadi: ishonchi chegaradan past
hodisalar yoziladi, lekin xabar yuborilmaydi.

**Qayta o'ynatish tekshiruvi** (dasturchi uchun): baholangan vaqt oralig'i yoki sessiya
yozuvlardan kesib saqlanadi va har o'zgarishdan keyin qayta o'ynatib o'lchanadi (to'g'ri, soxta,
o'tkazib yuborilgan hodisalar, oldingi o'lchov bilan farq). Baza o'zgarmaydi (`--dry-run`).

    uv run python -m tools.replay_check add-session s390 --sid 390 --expect handshake@12
    uv run python -m tools.replay_check add-window w1508 --from "2026-11-30 15:08" \
        --to "2026-11-30 15:10" --from-reviews
    uv run python -m tools.replay_check run

Panelda baholangan hodisalar qancha ko'p bo'lsa, o'lchov shuncha ishonchli.

### 3.8a. Telegramda mijoz sessiyasi
`/settings` da **"Mijoz sessiyasi zanjiri"** yoqilgan bo'lsa ruxsatli chatlarga (sessiya va stol
hodisalari alohida xabar bo'lib takrorlanmaydi). Sessiya davom etayotganda xabar kelmaydi;
tugagach butun zanjir birdan yuboriladi va keyingi sessiya zanjiri oldingisi tugagach boshlanadi.
Sessiya faqat mijoz kassir bilan qo'l kontakti qilganda (pul yoki narsa uzatish, qo'l berish),
kassirdan boshqa odam kassa stolidan narsa olganda yoki stolga narsa qo'yganda, yoki kassir
tomonidan narsa olganda ochiladi. Kirib, hech narsa qilmay chiqib ketgan odam yozilmaydi;
kassirning o'z harakati (ikki kassir qo'li) ham ish vaqtida yozilmaydi. Sessiya va uning videosi
birinchi shunday hodisadan 10 s oldin boshlanadi (`pre_event_s`). Mijoz chiqib ketgach sessiya
2 daqiqa qaytishini kutadi, lekin kassa oldiga boshqa odam kelsa darhol yopiladi. Qaytmasa
sessiya chiqib ketgan vaqt bilan tugaydi, video esa undan 10 s keyin tugaydi (`post_exit_s`).
Ikkala qiymat `/settings` dagi sessiya sozlamalarida. Mijozning
sessiyasi aniqlanmagan hodisa zanjirga tushmaydi: u darhol alohida xabar bo'lib ketadi
("Mijoz sessiyasi aniqlanmadi").
Tartib (barchasi birinchi xabarga javob; `#s123` heshtegi bilan sessiyaning hamma xabari topiladi):
1. 🟢 **Sessiya boshlandi**: mijoz yuzi va tanasi rasmi, ostida vaqt, kassa, mijoz (nechanchi
   tashrif) va kassir;
2. hodisa rasmlari albomi (avval pul, joyi sariq kontur bilan, takrorlangan hodisaga bitta
   rasm), ostida ixcham ro'yxat (takrorlar `×N`, ikki kamera ko'rgani belgilanadi). Ro'yxatda
   qo'l uchrashuvlari, stoldan olish va stolga qo'yish, ishdan tashqari vaqtdagi hodisalar va
   ikki kamera tasdiqlagan kassir tomoniga o'tish; qolganlari panelda;
3. faqat mijoz yuzi ko'rinadigan kameradan video (roli "mijoz yuzi", o'sha kassaniki; 720p,
   50 MB gacha qismlar; 20 daqiqadan uzunida boshi va oxiri);
4. videolar yuborilgach 🔴 **Sessiya tugadi**: vaqt oralig'i, davomiylik, qanday tugagani,
   "💵 Pul oldi-berdi bo'ldi" (bo'lsa) va hodisalar soni turi bo'yicha.
Xodim sessiyalari va ro'yxatga chiqadigan hodisasi yo'q sessiyalar yuborilmaydi. Faqat
yoqilgandan keyin boshlangan sessiyalar. Yuz rasmlari va videolar Telegram serverlariga ketadi.

### 3.9. Sahnalashtirilgan yozuvlar (`/staged`)
**Avtomatik videolar.** Har stol va qo'l hodisasining ikki kassa kamerasi videosi (3 s oldin va
keyin) o'zi yig'iladi. Videoni ko'rib bitta tugmani bosing (klaviatura raqamlari bilan), keyingisi
ochiladi. Qo'l hodisasida: **Pul berdi / So'rashdi / Boshqa narsa / Hodisa emas** (shu hodisa
rasmlariga ham qo'yiladi); stol hodisasida: **To'g'ri / Noto'g'ri** (Aniqlik hisobotiga kiradi).
Baholanmagan videolar 14 kundan keyin o'chadi (`/settings`), baholanganlari qoladi.

**Qo'lda yozish** yorlig'i:
Modellarni o'qitish uchun. Sahifa tepasida barcha kameralar jonli ko'rinib turadi (`vision`
ishlab turishi kerak). Ssenariy yonidagi ▶ tugmasini bosing, harakatni bajaring, **To'xtatish**
ni bosing. Qo'l harakatlari 4 xil: **Pul berish**, **Qo'l berib so'rashish**, **Boshqa narsa**
(puldan boshqa istalgan buyum), **Yaqin turish** (hech narsa uzatilmaydi). To'xtatilgach har
kamera klipi o'zi kesiladi va bir necha soniyada jadval ostida ochiladi (**Ko'rish**); asl
sifatdagi klipni yuklab olish mumkin. Klip chiqmasa qaychi tugmasi bilan qayta kesing, xato
yozuvni ✕ bilan yaroqsiz qiling. Har sinfga 200+ namuna.
Yozuvlar paytida `vision` ishlab tursa, natijani `uv run python -m tools.eval_desk` bilan
baholash mumkin; qo'l harakati ssenariylarida olingan rasmlarga ssenariy sinfi taklif qilinadi.

### 3.9a. Rasm belgilash (`/labeling`)
Qo'l kontakti bo'lganda (ikki odamning qo'llari stol ustida yaqinlashsa) rasm avtomatik olinadi.
Rasmda qo'llar (ko'k - kassir, to'q sariq - mijoz) va e'tibor beriladigan joy sariq kontur bilan
belgilangan, pastida oldingi va keyingi kadrlar. Har rasm uchun tanlang: **Pul berdi** (1),
**So'rashdi** (2), **Boshqa narsa** (3), **Hodisa emas** (4) yoki **Yaroqsiz** (0) - klaviatura
raqamlari bilan tez. Har sinfga 200+ rasm yig'ilgach model o'qitiladi va shundan keyin tizim qo'l
kontaktini o'zi "pul berdi / so'rashdi / boshqa narsa" deb ajratadi. Batafsil:
[belgilash.md](belgilash.md), [oqitish.md](oqitish.md).

### 3.10. Sozlamalar (`/settings`)
Yuz va kiyim bo'yicha tanish chegaralari, sessiyalar (qaytish muddati, ko'rinmaslik muddati),
saqlash muddati (yozuv, klip, namunalar, mehmon yuzlari), sessiyalar videosi hajmi chegarasi va
sessiyadan oldin/keyin saqlanadigan qism. Uzluksiz yozuv saqlanmaydi: faqat sessiyalar (va
sessiyaga bog'lanmay qolgan hodisalar, sahnalashtirilgan yozuvlar) videosi qoladi. Hodisasiz
vaqt yozuvi bir necha daqiqadan keyin o'chiriladi.

## 4. O'rnatish (Ubuntu server)
Tez ishga tushirish (systemd'siz): `make start` (barcha xizmatlar, panel http://127.0.0.1:8800),
`make stop`, `make status`, `make logs`. Doimiy ishlash uchun systemd:
```bash
git clone <repo> kassa-v2 && cd kassa-v2
sudo deploy/install.sh          # birinchi marta .env yaratadi va to'xtaydi
nano .env                       # DATABASE_URL, REDIS_URL, CAMERA_USER/PASSWORD, DATA_DIR
sudo deploy/install.sh          # paketlar, muhit, frontend, migratsiya, modellar, xizmatlar
```
Xizmatlar: `kassa-web`, `kassa-vision`, `kassa-recorder`, `kassa-notifier` (har biri to'xtasa
o'zi qayta ishga tushadi), `kassa-backup.timer` (har kuni 03:00). Holat:
`systemctl status kassa-*`, loglar: `journalctl -u kassa-vision -f` yoki `DATA_DIR/logs/`.

Boshqa kompyuterlardan HTTPS: `deploy/Caddyfile` da server IP sini yozing va
`sudo HTTPS=1 deploy/install.sh`.

Kameralar vaqti shu serverdan olinadi (`docs/ORNATISH.md`, "Vaqt (NTP)").

### Zaxira va tiklash
- Zaxira: `DATA_DIR/backups/kassa-*.dump` (baza) va `faces-*.tar.gz` (yuz rasmlari), 14 kun.
- Tiklash: xizmatlarni to'xtating, `deploy/restore.sh <dump> [faces.tar.gz]`, qayta ishga tushiring.

## 5. Yangi kassa qo'shish
1. Kassir va mijoz kameralarini o'rnating (kassir kamerasi mijoz turadigan joy, stol va ikkala
   odamning qo'llarini ko'rsin; mijoz kamerasi mijoz yuzini).
2. `/cameras` da kameralarni qo'shing (rol va kassa raqami bilan), `.env` ga login/parol.
3. `tools/configure_cameras.py` bilan sozlamalarni rejaga keltiring, NTP shu serverga.
4. `/floorplan` da yangi stolni (kassa raqami bilan) qo'shing, yangi kameralarni pol va stol
   bo'yicha kalibrlang, zonalarni tekshiring.
5. `sudo systemctl restart kassa-vision kassa-recorder`.
6. Yuklamani tekshiring: `uv run python -m tools.loadtest ...` (3 oqim ~25 kadr/s, ko'p oqimda
   [docs/qabul/yuklama.md](qabul/yuklama.md) ga qarang).

## 6. Muammolar
| Belgi | Nima qilish kerak |
|---|---|
| Kamera "Tahlil yo'q" | `systemctl status kassa-vision`, kamera tarmoqda ekanini tekshiring |
| "Kamera uzildi / to'sildi / qotdi / surildi" | Kamerani joyida tekshiring; surilgan bo'lsa qayta kalibrlang |
| Sessiyalar ochilmayapti | Sessiya faqat hodisada ochiladi (`/events` ni qarang); pol kalibrovkasi, stol zonalari va chizmadagi eshik joyini tekshiring |
| Xodim tanilmayapti | Xodim sahifasida yuz rakurslari to'liqligini tekshiring, kerak bo'lsa yana rasm qo'shing |
| Telegram kelmayapti | `/settings`: token, chat ruxsati, hodisa turi tanlangani, ovozsiz rejim o'chiqligi |
| Disk kam | `/settings` da saqlash muddati va yozuv hajmini kamaytiring |
