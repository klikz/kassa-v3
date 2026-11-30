# Kassa nazorati: qo'llanma

Tizim kassa xonasidagi kameralar orqali kim kirib-chiqqanini, kassa stolidagi harakatlarni va
ishdan tashqari vaqtda xonada odam bo'lishini kuzatadi, hodisalarni yozadi va Telegram'ga
xabar beradi. Panel brauzerda ochiladi: `http://<server IP>:8800` (HTTPS yoqilgan bo'lsa
`https://<server IP>`).

## 1. Rollar
| Rol | Nima qila oladi |
|---|---|
| **Admin** | Hammasi: kameralar, chizma, kalibrovka, jadval, xodimlar, sozlamalar, hodisalarni belgilash, foydalanuvchilar |
| **Kuzatuvchi** | Faqat ko'radi: bosh sahifa, jonli kuzatuv, sessiyalar, hodisalar, shaxslar, aniqlik |

Har bir o'zgarish **Amallar jurnali** (`/audit`) ga yoziladi: kim, qachon, nimani o'zgartirdi.

## 2. Kuzatuvchi uchun
- **Boshqaruv paneli** (`/`): hozir xonada nechta odam, bugungi sessiyalar, noaniq sessiyalar,
  belgilanmagan hodisalar, kameralar va server holati. Qizil ogohlantirishlar (disk kam, kamera
  to'xtagan, standart parol) adminga xabar berilishi kerak.
- **Jonli kuzatuv** (`/live`): har kamera tasviri. Ramka rangi odam qanday tanilganini bildiradi:
  yashil — yuz, ko'k — kiyim, kulrang — kuzatuv, sariq — noaniq. Yozuv `Ali · S12 · KIYIM 87%`:
  ism, sessiya raqami, usul va ishonch. O'ngda xona chizmasi va hozir ko'rinayotganlar.
- **Sessiyalar** (`/sessions`): har kirgan odamning tashrifi. Sessiya sahifasida vaqt chizig'i:
  qachon kirdi, qaysi kamerada qaysi usul bilan tanildi, kiyim namunalari, hodisalar, qachon va
  qanday chiqdi. **Noaniq** belgisi: tizim ikki odamni ajrata olmagan (masalan bir xil kiyim yoki
  birga kirib keyin ajralgan) — nomzodlar ko'rsatiladi.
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
Har kassir va kassa xodimi uchun yozuv yarating va yuzini **kamida 5 rakursda** ro'yxatga oling:
old, chap, o'ng, yuqoridan (ko'zoynak taqsa, u bilan ham). Rasm yuklash yoki "Kameradan olish":
xodim kameraga yaqin turadi va har bosishda boshini boshqa tomonga buradi. Xodim deb tanilgan
odam ishdan tashqari vaqtda ham ogohlantirish bermaydi; uning stoldan olishi yoki qo'yishi
kuzatilmaydi (faqat kirgan odam - mijoz harakati yoziladi).

### 3.5. Shaxslar (`/persons`)
Notanish odam yuzi birinchi ko'rilganda "Mehmon #N" ochiladi. Bir odam ikki marta ochilgan
bo'lsa, ikkalasini belgilab **Birlashtirish**: yuzlar, sessiyalar va hodisalar bitta shaxsga
o'tadi. **O'chirish**: yuz ma'lumotlari butunlay o'chadi, sessiyalar tarix uchun qoladi.

### 3.6. Ish jadvali (`/schedule`)
Hafta kunlari bo'yicha ish soatlari, bayramlar va ko'chirilgan ish kunlari. Jadvaldan tashqarida
xonada odam ko'rinsa (3 s uzluksiz yoki ikki kamerada) hodisa yoziladi, 5 s ichida xodim deb
tanilmasa Telegram ogohlantirish (10 daqiqada ko'pi bilan bir marta).

### 3.7. Telegram (`/settings`)
1. @BotFather'dan bot yarating, tokenni "Telegram bot" bo'limiga kiriting (saqlangandan keyin
   ko'rsatilmaydi).
2. Botni kerakli guruhga qo'shing — guruh ro'yxatda nomi bilan paydo bo'ladi. **Ruxsat bering**
   va qaysi hodisalar kelishini, rasm yuborilishini tanlang.
3. "Panel manzili" kiritilsa, xabarda "Panelda ochish" havolasi bo'ladi.
4. **Ovozsiz rejim**: hodisalar yoziladi, lekin xabar yuborilmaydi (sozlash davri uchun).

### 3.8. Hodisalarni belgilash va aniqlik
Har hodisa sahifasida **To'g'ri / Noto'g'ri** belgilang (izoh bilan). Noto'g'ri odamga yozilgan
hodisani boshqa sessiyaga ko'chirish mumkin. **Aniqlik** (`/accuracy`) sahifasi shu belgilardan
tuziladi: hodisa turi va kamera bo'yicha to'g'ri ulush, haftalik dinamika. Aniqlik keskin
pasaysa Telegram'ga xabar keladi. Shu sahifada **chegara** sozlanadi: ishonchi chegaradan past
hodisalar yoziladi, lekin xabar yuborilmaydi.

### 3.9. Sahnalashtirilgan yozuvlar (`/staged`)
Modellarni o'qitish uchun: ssenariyni (masalan "Pul berish: dasta") bosib boshlang, harakatni
bajaring, to'xtating. Vaqt belgilanadi, kameralar yozuvidan klip kesiladi. Har sinfga 200+ namuna.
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
sessiyadan oldin/keyin saqlanadigan qism. Uzluksiz yozuv saqlanmaydi: faqat xonada odam bo'lgan
vaqt videosi qoladi.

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
| Sessiyalar ochilmayapti | Pol kalibrovkasi va chizmadagi eshik joyini tekshiring |
| Xodim tanilmayapti | Xodim sahifasida yuz rakurslari to'liqligini tekshiring, kerak bo'lsa yana rasm qo'shing |
| Telegram kelmayapti | `/settings`: token, chat ruxsati, hodisa turi tanlangani, ovozsiz rejim o'chiqligi |
| Disk kam | `/settings` da saqlash muddati va yozuv hajmini kamaytiring |
