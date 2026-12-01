# Kassa hodisalarini aniqlash va yozib borish dasturi

## Maqsad
Kassa xonasidagi hodisalarni kameralar orqali avtomatik aniqlab, yozib boradigan dastur kerak. Hozircha faqat reja tayyor, kod yozilmagan. Kameralar hali o'rnatilmagan.

Kelishilgan talablar:
- Har bir kirgan odam bazaga qo'shiladi, ismini UI'dan o'zgartirish mumkin. Kassirlar va kassa xodimlari uchun alohida ro'yxat.
- (2026-11-30) Sessiya faqat tasdiqlangan hodisada (oldi-berdi, stol hodisalari, ishdan tashqari begona) ochiladi va hodisadan 10 s oldin boshlanadi; hodisasiz tashrifning sessiyasi, xabari va videosi bo'lmaydi.
- Sessiya odam chiqib ketganda yopiladi (qisqa chiqib qaytsa, o'sha sessiya davom etadi).
- Stoldan narsa olish har kim uchun yoziladi, kim olgani bilan. Begona olsa Telegramga ogohlantirish.
- Pul berishni oddiy qo'l berib so'rashishdan ajratish.
- Ish jadvali (hafta kunlari, soatlar, bayramlar) UI'dan sozlanadi. Ishdan tashqari begona odam aniqlansa ogohlantirish.
- Hozir 1 ta kassa nuqtasidan boshlanadi, keyin 2–3 tagacha kengaytiriladi. NVIDIA RTX 4090 (24 GB), natija web panel va Telegramda.
- Kameralar: 1 ta umumiy + har kassaga 2 ta (mijozga va kassirga qaratilgan). Boshlanishda jami 3 ta.
- Xona chizmasi UI'da yaratiladi: stollar, kassir joyi, mijoz kirish eshigi.
- Ochiq stol (oyna yoki darcha yo'q). Xodimlar har xil kiyimda.
- Kassa dasturi bilan bog'lanish yo'q. Eshik datchigi va karta tizimi yo'q: hamma narsa faqat kameralardan aniqlanadi.
- YOLO26 shart emas. Har vazifa uchun aniqroq va ruxsat beruvchi litsenziyali model o'z videomizda solishtirib tanlanadi.

## Kameralar (boshlanishda 3 ta)
| Kamera | Joyi | Vazifasi |
|---|---|---|
| Umumiy (1) | Eshikka qarama-qarshi burchak, shiftga yaqin, 8 MP (4K) keng burchakli | Kirish/chiqish, kirgan odam yuzi va butun tanasi (kiyim), xona bo'yicha kuzatuv, tungi nazorat |
| Mijoz kamerasi (har kassaga 1) | Kassir orqasida, 2.5–3 m balandlikda, 35–45° pastga, ~20–30° yonga surilgan | Mijoz yuzi, mijoz qo'llari, stol |
| Kassir kamerasi (har kassaga 1) | Mijoz tomonida, shu balandlik va burchakda, yonga surilgan | Kassir yuzi, kassir qo'llari, stol |

**Joriy kameralar (1-kassa):**
| ID | Kamera | IP | Vazifasi |
|---|---|---|---|
| `cam-general` | Umumiy | 192.168.0.52 | Eshik, kirish/chiqish, butun tana va kiyim, xona, tungi nazorat |
| `cam-k1-customer` | Mijoz yuzi | 192.168.0.24 | Mijoz yuzi (asosiy yuz manbai), mijoz qo'llari old tomondan |
| `cam-k1-cashier` | Kassirga qaratilgan | 192.168.0.21 | Kassir yuzi va qo'llari. Mijoz yon tomondan ko'rinadi va **mijoz turgan joy asosan shu kamerada yaxshi ko'rinadi**: mijozning stol oldidagi o'rni, mijoz qo'llari va qo'l egasini aniqlash uchun asosiy kamera |

- Kamera manzili IP + kanal (yoki to'liq RTSP URL) sifatida saqlanadi, keyinchalik NVR orqali ulash ham mumkin bo'lsin.
- Login va parol hamma kamerada bir xil. Ular kodda va repoda saqlanmaydi: faqat serverdagi `.env` faylida (`CAMERA_USER`, `CAMERA_PASSWORD`), har kamera uchun alohida qiymat berish ham mumkin. UI'da parol ko'rsatilmaydi, faqat o'zgartiriladi.
- Kamera ishlab chiqaruvchisi va RTSP yo'li (asosiy va qo'shimcha oqim) 3-bosqichda kameraga ulanib aniqlanadi (ONVIF orqali avtomatik topish ham qo'shiladi). Kameralar hozir faqat Ubuntu server tarmog'idan ko'rinadi.
- Kassir kamerasida mijoz yon tomondan ko'rinishi sababli, mijoz qo'lining egasi va qaysi tomondan stolga kirgani asosan shu kameradan olinadi; mijoz kamerasi yuz va qo'shimcha burchak uchun.

Kassa kameralari bir-biriga qarama-qarshi turadi. Har birida qarshidagi odamning yuzi, ko'kragi, qo'llari va butun stol ko'rinadi. Yonga surilgani uchun yaqin turgan odamning boshi stol o'rtasini to'smaydi. Bir kamerada to'silgan qo'l odatda ikkinchisida ko'rinadi.

Joylashtirish qoidalari:
- Eshik umumiy kamerada aniq ko'rinadi, kirgan odam kameraga yuzi bilan qarab keladi.
- Ish vaqtida umumiy kamera IR (oq-qora) rejimga o'tmaydi, kiyim rangi yo'qolmasin. Eshik oldida va kassada doimiy, bir tekis yorug'lik.
- Kamera joylari UI'dagi xona chizmasida belgilanadi va ko'rish burchagi ko'rsatiladi. Bo'sh qolgan joylarni panel o'zi ko'rsatadi.
- Yangi kassa qo'shilganda chizmaga stol va uning 2 kamerasi qo'shiladi, kod o'zgarmaydi.
- Keyin qo'shimcha kamera olinsa, birinchi navbatda eshik kamerasi tavsiya qilinadi (sessiya ochishdagi xatolarni eng ko'p kamaytiradi). Rejada uning uchun ixtiyoriy joy bor.

Talab: IP, RTSP, PoE, kassa kameralari 4 MP, umumiy 8 MP, H.265, WDR, IR tungi ko'rish, 25 fps, qat'iy IP manzil. Kompyuterga simli LAN, PoE switch.

Disk: uzluksiz yozuv saqlanmaydi, faqat sessiyalar (hodisali tashriflar, oldin/keyin 15 s) videosi 7 kun; to'liq yozuv 3 kamera ≈ 65-150 GB/kun bo'lgani uchun hajm hodisalar soniga bog'liq. Hodisa kliplari 90 kun saqlanadi (sozlanadi).

GPU: RTX 4090 (24 GB). Bu zaxira aniqlikka sarflanadi:
- Barcha kameralar 25 kadr/s da tahlil qilinadi (umumiy ham).
- Har vazifada modelning katta o'lchamlari (L/X) olinadi, tezlik emas aniqlik ustuvor.
- Kassa kameralarida stol zonasi kesib olinib yuqori o'lchamda (≈1280 px) tahlil qilinadi: kichik buyum va pulni topish uchun eng katta foyda.
- Ikki bosqichli tekshiruvning og'ir modeli navbat kutmasdan deyarli darhol ishlaydi.
- Modellarni o'qitish ham shu kompyuterda (ma'lumot tashqariga chiqmaydi); o'qitish ish vaqtidan tashqari yoki tahlil yuklamasini cheklab bajariladi.
- 3 kassagacha (7 kamera) kengayish katta modellar bilan ham sig'ishi kutiladi, yuklama sinovida tekshiriladi.

Kompyuter talabi: 1000 W blok quvvati, yaxshi sovutish (24/7 ishlaydi), 64 GB RAM, kamida 8 yadroli CPU (video dekodlash NVDEC'da), tizim uchun NVMe SSD + video uchun alohida HDD.

## Texnologiya
Aniq versiyalar kod yozishda tekshirilib, `uv.lock` va `package-lock.json` da qotiriladi. Ubuntu 26 bilan GPU kutubxonalari mosligi 1-bosqich boshida tekshiriladi. Kod `D:\premier\kassa` da yoziladi, ishlash muhiti Ubuntu.

**Backend**
| Vazifa | Vosita |
|---|---|
| Til | Python 3.12 (`uv` bilan alohida muhit, tizim Python'iga tegilmaydi) |
| API va WebSocket | FastAPI + Uvicorn |
| Ma'lumot tekshirish, sozlamalar | Pydantic, pydantic-settings, `.env` |
| Ma'lumotlar bazasi | Mavjud lokal PostgreSQL (alohida `kassa` bazasi va foydalanuvchisi), SQLAlchemy 2, psycopg 3, Alembic |
| Redis (mavjud lokal) | Login sessiyalari, urinishlarni cheklash, jarayonlararo xabarlar (Pub/Sub, Streams), jonli kadrlar |
| Auth | argon2-cffi, sessiya Redis'da |
| Fon vazifalari (tozalash, hisobot) | APScheduler |
| Telegram | Bot API, httpx, navbat PostgreSQL'da (internet yoki Redis uzilsa ham yo'qolmaydi) |

**Frontend**
| Vazifa | Vosita |
|---|---|
| Asos | React 19, TypeScript, Vite, Node.js LTS (faqat build) |
| Dizayn | Tailwind CSS, shadcn/ui, lucide ikonkalar |
| Sahifa URL'lari | React Router |
| Server ma'lumoti, jadvallar | TanStack Query, TanStack Table |
| Formalar | React Hook Form + Zod |
| Grafiklar | Recharts |
| Zona va chiziq chizish | react-konva |
| Jonli tasvir | WebSocket (ma'lumot), MJPEG (tasvir). O'zbek tilida. Statik fayllarni FastAPI beradi |

**Video va sun'iy intellekt**
| Vazifa | Vosita |
|---|---|
| RTSP o'qish, yozish, klip | FFmpeg (NVDEC), qayta kodlamasdan segmentlash |
| Kadr bilan ishlash | OpenCV, NumPy |
| Modelni GPU'da ishlatish | ONNX Runtime: TensorRT (FP16) bajaruvchisi, ishlamasa CUDA. Bir nechta kameraning kadrlari bitta paketda (batch) yuboriladi |
| Odam detektori | Boshlang'ich RTMDet. Solishtiriladi: D-FINE, RT-DETRv2, RF-DETR |
| Tana nuqtalari | Boshlang'ich RTMPose. Solishtiriladi: RTMO (ko'p odamda tezroq) |
| Barmoq nuqtalari (kassa kameralarida) | RTMW / RTMPose whole-body (har qo'lda 21 nuqta): kaft ochiqmi, ushlaganmi, qo'l siqishmi |
| Kuzatuv | ByteTrack (bitta kamera ichida) + pol xaritasida umumiy trek (pastda) |
| Yuz | OpenCV YuNet + SFace. Ruxsat beruvchi litsenziyali aniqroq model topilsa o'z videomizda solishtiriladi |
| Kiyim bo'yicha tanish | OSNet (torchreid, MIT) va OpenVINO person re-ID solishtiriladi, g'olibi o'z kameralarimiz videosida qo'shimcha o'qitiladi |
| Vektor saqlash va qidirish | PostgreSQL'da saqlanadi, xotirada NumPy bilan qidiriladi (`pgvector` shart emas) |
| Buyum va pul detektori | Kassa kameralari uchun o'z videomizda o'qitiladi, ikki ko'rinish natijasi birlashtiriladi. Nomzodlar: D-FINE, RF-DETR, RTMDet |
| Qo'l harakati klassifikatori | Ikki oqimli: barmoq nuqtalari ketma-ketligi (ST-GCN turidagi) + qo'l atrofi videosi (X3D yoki VideoMAE kichik). PyTorch'da o'qitib ONNX'ga eksport |
| Belgilash | Label Studio (`uv` bilan alohida muhitda, faqat o'qitish davrida) |

**Model tanlash qoidasi.** YOLO26 ishlatilmaydi. Har vazifa uchun 2–3 nomzod 3-bosqichda yig'ilgan o'z videomizda bir xil sharoitda o'lchanadi: aniqlik (mAP, nuqta xatosi, re-ID Rank-1), to'sib qolganda adashish, RTX'dagi kadr tezligi. Eng aniq va tezlik talabiga sig'adigani olinadi (RTX 4090 da odatda eng katta o'lcham). Modellar almashtiriladigan interfeys ortida. Faqat ruxsat beruvchi litsenziyali kod va vaznlar (Apache 2.0, MIT va shu kabi): Ultralytics YOLO (AGPL) va InsightFace tayyor modellari (faqat notijoriy) ishlatilmaydi. Har bir model va vaznlari litsenziyasi (shu jumladan o'lchamlari bo'yicha farq qiladiganlari, masalan RF-DETR) qo'shishdan oldin tekshiriladi.

**Ikki bosqichli tahlil.** Real vaqtda katta modellar ishlaydi, ikkinchi bosqichda undan ham og'irroqlari (masalan, video klassifikatorning katta varianti, bir nechta modeldan ovoz berish). Qo'l kontakti, stoldan narsa olish yoki NOANIQ bog'lanish bo'lsa, oxirgi 5 soniyalik to'liq o'lchamli kadrlar xotirada saqlanadi va bo'sh GPU vaqtida og'irroq modellar bilan qayta tekshiriladi. Natija hodisani tasdiqlaydi, o'zgartiradi yoki bekor qiladi. Ikkala natija ham saqlanadi.

**Vaqt sinxronizatsiyasi.** Kameralarda NTP yoqiladi, lekin kadr vaqti RTSP vaqt belgisidan (RTCP) olinadi. Kameralar orasidagi kechikish o'lchab turiladi va to'g'rilanadi, chunki kameralararo bog'lash shunga tayanadi.

**Jarayonlar** (biri to'xtasa boshqalari ishlayveradi): `recorder` (har kamera uchun yozish), `vision` (tahlil va hodisa qoidalari), `web` (API va panel), `notifier` (Telegram). Doimiy ma'lumot PostgreSQL'ga yoziladi, jonli ma'lumot `vision` dan `web` ga Redis orqali boradi. Video, klip va rasmlar diskda, bazada faqat yo'li.

**Ishga tushirish va ishlab chiqish**
| Vazifa | Vosita |
|---|---|
| Tizim | Ubuntu 26, NVIDIA drayver, CUDA. **Docker ishlatilmaydi** |
| Xizmat sifatida ishlash | systemd xizmatlari (avtomatik ishga tushish va qayta tiklanish), alohida tizim foydalanuvchisi |
| O'rnatish | `deploy/install.sh`, unit fayllar, qo'llanma. Ulanish ma'lumotlari `.env` da (`DATABASE_URL`, `REDIS_URL`), foydalanuvchi o'zi kiritadi |
| Zaxira nusxa | `pg_dump` systemd timer orqali |
| Tarmoq | Lokal tarmoq; boshqa kompyuterdan kirish bo'lsa Caddy (apt paketi) orqali HTTPS |
| Loglar | loguru, fayllarni aylantirish |
| Test va sifat | pytest, ruff; Vitest, Playwright, ESLint |
| Versiya nazorati | git |

## Tuzilma
```
kassa-v2/
  app/
    capture/    # RTSP/fayl manbalari, yozish, klip
    vision/     # detektor, poza, tracker, yuz, qo'l/pul modeli
    logic/      # sessiya, zonalar, hodisa qoidalari, ish jadvali
    storage/    # modellar, repo, saqlash muddati
    web/        # FastAPI API, auth, rollar, WebSocket
    notify/     # Telegram
  frontend/     # React ilovasi
  tools/        # zona chizish, video yig'ish, replay, baholash
  deploy/       # install.sh, systemd unit va timer fayllari
  tests/
  .env.example
  pyproject.toml
  README.md
```
Maxfiy qiymatlar (kamera paroli, bot token) `.env` faylida.

## Xona chizmasi
UI'da (`/floorplan`) admin xonani chizadi:
- xona o'lchamlari (metrda), devorlar, ustunlar;
- mijoz kirish eshigi (bir nechta eshik bo'lishi mumkin), xodim eshigi bo'lsa alohida;
- kassa stollari: joyi, o'lchami, burilishi, raqami;
- har stolda **kassir tomoni** va **mijoz tomoni**;
- kameralar joyi, balandligi, yo'nalishi va ko'rish burchagi.

Kalibrovka: har kamera tasvirida va chizmada kamida 4 ta mos nuqta belgilanadi (masalan stol burchaklari) → homografiya. Shundan keyin har kameradagi odam chizmada nuqta bo'lib ko'rinadi.

Chizmadan avtomatik olinadi: eshik zonasi va kirish/chiqish chiziqlari, stol zonalari, kassir va mijoz tomonlari. Har kamera tasvirida zonalar qo'lda tuzatilishi mumkin. Chizma versiyalanadi, stollar surilsa yangi versiya ochiladi va eski hodisalar eski chizmaga bog'liq qoladi. Jonli kuzatuv sahifasida chizma ustida odamlar real vaqtda ko'rinadi.

## Hodisalar mantig'i
**Umumiy trek.** Har kameradagi odam pol xaritasiga proyeksiya qilinadi va xona bo'yicha bitta umumiy trek yuritiladi. Bir nechta kamera bir odamni ko'rsa, ular birlashtiriladi. Xonada odam kam bo'lgani uchun har yangi ko'rinish ochiq sessiyalarga umumiy optimallash (Hungarian) bilan biriktiriladi. Xarajat: joy, vaqt, harakat yo'nalishi, bo'y (homografiyadan), kiyim, yuz. Har birini alohida chegara bilan solishtirishdan bu aniqroq.

**Sessiya.** Eshik datchigi va eshik kamerasi yo'q, shuning uchun kirish va chiqish umumiy kamerada eshik zonasidan o'tish yo'nalishi bo'yicha aniqlanadi. Kirish → tashrif xotirada boshlanadi (bazaga sessiya bo'lib birinchi tasdiqlangan hodisada yoziladi), kiyim va mavjud bo'lsa yuz saqlanadi → yuz bazadan qidiriladi → topilmasa yangi "Mehmon #N". Umumiy kamerada yuz sifati past bo'lsa, sessiya "yuzsiz" ochiladi va odam kassaga kelganda mijoz kamerasidagi sifatli yuz bilan bog'lanadi (shaxs aniqlanadi, kerak bo'lsa mavjud shaxsga birlashtiriladi). Ikki kishi birga kirib bitta trek bo'lib qolsa va keyin ikkiga ajralsa, sessiya ham ikkiga bo'linadi va ajralgan paytgacha bo'lgan hodisalar NOANIQ belgisini oladi. Chiqish chizig'idan tashqariga o'tish → yopiladi. "N daqiqa ko'rinmaslik" faqat zaxira usul va alohida belgi bilan ko'rsatiladi.

**Kiyim bo'yicha tanish.** Umumiy kamera sessiya ochganda yuz bilan birga tashqi ko'rinishni ham saqlaydi: tana bo'yicha re-ID vektori (tanlangan re-ID modeli, almashtiriladigan interfeys), ustki va pastki kiyim ranglari, bir nechta rakursdagi namuna rasmlar. Kuzatuv davomida har kameradan yangi sifatli namunalar qo'shiladi (orqa, yon ko'rinish, kamera ranglari farqi). Yangi namuna faqat bog'lanish ishonchli bo'lganda qo'shiladi, aks holda xato ko'payib ketadi. Yuzi ko'rinmagan odam boshqa kamerada kiyimi bo'yicha ochiq sessiyalar orasidan topiladi. Kiyim namunasi faqat shu sessiyaga tegishli (ertaga kiyim o'zgaradi), doimiy tanish yuz bo'yicha. Xodimlar ham har xil kiyimda, shuning uchun kiyim bo'yicha tanish ular uchun ham kun davomida ishlaydi. Har kuni xodimning birinchi kirishida kiyimi yuz orqali shu kunga bog'lanadi. Umumiy kamera kirgan odamni boshdan oyoqqacha ko'rishi kerak. Kassa kameralari faqat yuqori tanani ko'radi, shuning uchun ular bilan solishtirishda faqat ustki kiyim ishlatiladi.

**Aniqlash usuli ko'rsatiladi.** Har bog'lanish uchun usul va ishonch foizi saqlanadi:
| Belgi | Usul |
|---|---|
| YUZ | Yuz bazadagi shaxsga mos keldi |
| KIYIM | Tashqi ko'rinish ochiq sessiyaga mos keldi |
| KUZATUV | Shu kamerada uzluksiz kuzatilmoqda |
| JOY | Kameralararo joylashuv va vaqt mos keldi |
| QO'LDA | Operator belgiladi |
| NOANIQ | Bir nechta nomzod bor |

Bir necha belgi birga ishlatiladi. Ustuvorlik: qo'lda > yuz > uzluksiz kuzatuv > kiyim va joy. Keyin yuz ko'rinib, kiyim bo'yicha qaror xato chiqsa, sessiya va hodisalar qayta bog'lanadi va o'zgarish tarixda qoladi. O'xshash kiyimda farq kichik bo'lsa NOANIQ qo'yiladi.

UI'da:
- **Kuzatuv** sahifasi: jonli tasvir, har odam ustida ramka, ismi, sessiya raqami va masalan `KIYIM 87%`.
- **Sessiya** sahifasi: vaqt chizig'i, qaysi kamerada qachon va qaysi usulda tanilgani, solishtirilgan rasmlar yonma-yon.
- Hodisa kartasi va Telegram xabarida ham usul va ishonch.

**Parallel sessiyalar.** Har bir odamga alohida sessiya ochiladi, bir vaqtda bir nechtasi ochiq turadi. Birga yoki ketma-ket kirganlar alohida kuzatiladi. Har sessiyaning o'z boshlanish va tugash vaqti va hodisalar ketma-ketligi bor. Hodisa kirish tartibiga emas, qo'l egasining sessiyasiga yoziladi. Misol: A kirdi → B kirdi → B pul oldi → B chiqdi (B sessiyasi yopildi, pul olish unda) → keyinroq A chiqdi. Odamlar bir-birini to'sib, bog'lanish noaniq qolsa, hodisa "egasi aniqlanmagan" deb nomzod sessiyalar bilan yoziladi va operator UI'da to'g'risini tanlaydi. Chiqishda yuz va kiyim bo'yicha qaysi sessiya yopilishi tekshiriladi; xato bo'lsa UI'da hodisani boshqa sessiyaga ko'chirish mumkin.

**Shaxslar bazasi.** Rol: kassir, kassa xodimi, mehmon. UI: ism o'zgartirish, rol berish, dublikatlarni birlashtirish, xodim rasmlarini yuklash, shaxsni o'chirish. Xodim yuzi kamida 5 rakursda ro'yxatga olinadi (old, ikki yon, yuqoridan, ko'zoynak bo'lsa u bilan). Har shaxs uchun bir nechta yuz vektori saqlanadi. Yuz chegarasi bitta umumiy emas, o'z videomizda sozlanadi.

**Stoldan narsa olish.** Stol zonasi va kassir/mijoz tomonlari chizmadan olinadi. Ochiq stol bo'lgani uchun ikki tomondan ham qo'l yetadi.
- Bosqich 1 (qoidalar): ikkala kassa kamerasida stol yuzasidagi buyumlar qo'l kirishidan oldin va chiqqandan keyin solishtiriladi. Buyum yo'qolgan va qo'lda paydo bo'lgan bo'lsa → "olish". Bir kamerada to'silgan bo'lsa ikkinchisining natijasi olinadi.
- Bosqich 2: o'qitilgan detektor (pul, hujjat, telefon, boshqa) va barmoq nuqtalari bo'yicha ushlash.
- Qo'l egasi: bilak → tirsak → yelka → tana bog'lanishi (har odamning qo'llari unga qaragan kamerada yaxshi ko'rinadi) va qo'l stolning qaysi tomonidan kirgani (stol tekisligi kalibrovkasi bo'yicha). Ikkalasi kelishmasa NOANIQ.
- Mijoz kassir tomonidagi buyumni olsa yoki kassir tomoniga o'tsa (chizmadagi chiziq) alohida, yuqori darajali hodisa.

**Qo'ldan qo'lga.** Ikki xil odamning qo'llari yaqinlashsa (ikkala kassa kamerasidagi qo'l nuqtalari stol tekisligiga proyeksiya qilinib, masofa bo'yicha), ikkala ko'rinishdan 2–3 soniyalik qo'l atrofi klipi va barmoq nuqtalari ketma-ketligi klassifikatorga beriladi: `pul berish` / `qo'l berib so'rashish` / `boshqa buyum` / `noaniq`. Farqlovchi belgilar: qo'l siqishda kaftlar to'liq yopishadi va qo'llar tebranadi; pul berishda barmoqlar ushlash holatida, buyum bir qo'ldan chiqib boshqasida paydo bo'ladi. Yo'nalish (kim → kim) buyum qaysi qo'lda oldin va keyin bo'lganidan. Shubhali hodisalar ikkinchi bosqichda og'ir model bilan qayta tekshiriladi. Model tayyor bo'lguncha "qo'l kontakti" deb yoziladi. Summa aniqlanmaydi.

**Ishdan tashqari.** Jadvaldan tashqarida odam aniqlansa darhol yozuv. Soxta ogohlantirishni kamaytirish uchun odam bir necha soniya uzluksiz ko'rinishi yoki bir vaqtda umumiy va kassa kamerasida ko'rinishi kerak (soya, chiroq, hasharot filtrlanadi). Bir necha soniyada xodim deb tanilmasa (yuz ko'rinmasa ham) Telegram ogohlantirish. Takroriy xabarlar cheklanadi. Kamera uzilishi, to'silishi yoki surilib qolishi (kalibrovka nuqtalari joyidan ketsa) ham xabar qilinadi.

Har bir hodisada: vaqt, kamera, sessiya, shaxs, ishonch darajasi, rasm, klip. Operator UI'da "to'g'ri / noto'g'ri" belgilaydi, bu keyingi o'qitishga ketadi.

## Aniqlikni sozlash jarayoni
- **Sahnalashtirilgan yozuvlar ssenariy bilan:** har kassada, har xil odamlar va kiyimlar bilan, har sinfga 200+ namuna: pul berish, qo'l berib so'rashish, boshqa narsa uzatish, shunchaki yaqin turish, stoldan olish, stolga qo'yish. Ssenariy ro'yxati va yozib olish vositasi `tools/` da.
- **Ovozsiz rejim (kamida 2 hafta):** Telegram o'chiq, hodisalar faqat yoziladi va operator belgilaydi. Shu davrda chegaralar har kamera va har hodisa turi uchun alohida sozlanadi.
- **Ishonch foizini kalibrlash:** model ko'rsatgan 80% haqiqatda taxminan 80% to'g'ri bo'lishi uchun belgilangan ma'lumotda kalibrlanadi.
- **Doimiy o'qitish:** operator "noto'g'ri" deb belgilagan hodisalar keyingi o'qitishga qiyin namuna sifatida qo'shiladi. Yangi model eski modeldan yomonroq bo'lmasa (bir xil test to'plamida) ishga tushiriladi.
- **Haftalik aniqlik hisoboti:** har hodisa turi va har kamera bo'yicha operator tasdiqlagan ulush. Keskin pasaysa (kamera surilgan, yorug'lik o'zgargan) ogohlantirish.

## Web panel
**Dizayn.** Zamonaviy ko'rinish: yon menyu, yorug' va qorong'i mavzu, ko'rsatkich kartalari va grafiklar, filtrlanadigan jadvallar, rasm va klip ko'rish oynasi, telefon va planshetga moslashuv, yuklanish, bo'sh va xato holatlari.

**Sahifalar** (har biri alohida URL, yangilash va havolani ulashish ishlaydi, filtrlar URL'da saqlanadi):
| URL | Sahifa | Kim ko'radi |
|---|---|---|
| `/login` | Kirish | hamma |
| `/` | Boshqaruv paneli | admin, kuzatuvchi |
| `/live`, `/live/:cameraId` | Jonli kuzatuv | admin, kuzatuvchi |
| `/sessions`, `/sessions/:id` | Sessiyalar | admin, kuzatuvchi |
| `/events`, `/events/:id` | Hodisalar | admin, kuzatuvchi |
| `/persons`, `/persons/:id` | Shaxslar bazasi | admin, kuzatuvchi |
| `/staff`, `/staff/:id` | Kassir va kassa xodimlari | admin, kuzatuvchi |
| `/floorplan` | Xona chizmasi va kalibrovka | admin, kuzatuvchi (faqat ko'rish) |
| `/cameras`, `/cameras/:id/zones` | Kameralar va zonalar | admin, kuzatuvchi (faqat ko'rish) |
| `/accuracy` | Aniqlik hisoboti | admin, kuzatuvchi |
| `/schedule` | Ish jadvali | admin, kuzatuvchi (faqat ko'rish) |
| `/settings` | Telegram, saqlash muddati, chegaralar | admin, kuzatuvchi (faqat ko'rish) |
| `/users`, `/users/:id` | Foydalanuvchilar | admin, kuzatuvchi (faqat ko'rish) |
| `/audit` | Amallar jurnali | admin, kuzatuvchi (faqat ko'rish) |
| `/profile` | O'z profili | admin, kuzatuvchi (faqat ko'rish) |

**Auth.** Login va parol. Sessiya HttpOnly, SameSite cookie'da (server tomonda bekor qilinadi), CSRF himoyasi, parol argon2 xeshi, noto'g'ri urinishlarni cheklash. Rasm, klip, jonli oqim va WebSocket ham faqat kirgan foydalanuvchiga.

**Foydalanuvchilar.** Admin UI'dan profil yaratadi (ism, login, parol, rol), tahrirlaydi, parolni tiklaydi, o'chirib qo'yadi. O'chirilgan yoki roli o'zgargan foydalanuvchi sessiyasi darhol bekor bo'ladi. Oxirgi faol adminni o'chirish yoki rolini tushirish taqiqlanadi.

**Rollar.**
- `admin`: hamma narsa.
- `kuzatuvchi`: faqat ko'rish. Hech narsa o'zgartira olmaydi (o'z parolini ham, uni admin tiklaydi). Tugmalar yashiriladi va asosiy himoya serverda: kuzatuvchining har qanday o'zgartiruvchi so'rovi (login va chiqishdan tashqari) 403 qaytaradi.

**Default admin.** Birinchi ishga tushishda foydalanuvchi yo'q bo'lsa `admin` / `admin123` yaratiladi. Parol o'zgartirilmaguncha admin panelida ogohlantirish turadi. Bu parol oson topiladi, ishga tushirishdan oldin almashtirish kerak.

## Bosqichlar
1. **Asos** (kamerasiz, video fayl va veb-kamera bilan): loyiha, GPU tekshiruvi, manbalar, DB, auth va rollar, foydalanuvchilar sahifasi, web panel karkasi, xona chizmasi muharriri, zonalar.
2. **Sessiya va nazorat:** bitta kamera ichida kuzatuv, pol xaritasida umumiy trek, yuz bazasi, kiyim bo'yicha tanish, aniqlash usulini ko'rsatadigan kuzatuv sahifasi, sessiyalar, ish jadvali, Telegram.
3. **O'rnatish:** chizma bo'yicha kameralar, bo'sh joylar tekshiruvi, kalibrovka, vaqt sinxronizatsiyasi, klip yozish, 1–2 hafta video yig'ish va sahnalashtirilgan yozuvlar. Nomzod modellarni solishtirish.
4. **Stol hodisalari (qoidalar):** stol buyumlarini solishtirib olish, qo'l kontakti, ikki bosqichli tekshiruv.
5. **O'qitish:** Label Studio'da belgilash, pul detektori, barmoq nuqtalari + video klassifikatori, re-ID qo'shimcha o'qitish, kalibrlash, baholash.
6. **Ovozsiz rejim (2+ hafta)** va chegaralarni sozlash.
7. **Ishga tushirish:** Ubuntu'ga o'rnatish, systemd xizmatlari, avtomatik qayta ishga tushish, saqlash muddati, zaxira nusxa, aniqlik hisoboti, qo'llanma.

Tasdiqdan keyin avval 1–2-bosqich yoziladi. 4–6-bosqich real videoga bog'liq.

## Cheklovlar va xavflar
- Aniqlik 100% bo'lmaydi. Pul/so'rashish ajratish real ma'lumot bilan o'qitilgandan keyingina ishonchli bo'ladi.
- Niqob, orqa tomon, yomon yorug'lik dublikat shaxslarga olib keladi (UI'da birlashtirish bor).
- Eshik datchigi, karta tizimi va eshik kamerasi yo'q: kirish/chiqish faqat umumiy kameraga tayanadi. Ikki kishi birga kirsa bitta trek bo'lib qolishi mumkin; umumiy kamera to'silsa xonaning o'sha qismida kuzatuv uziladi.
- Kassaga kelmagan odamning yuzi olinmasligi mumkin, u faqat kiyim bilan qayd etiladi.
- Tepadan kamera yo'q: pul qiya burchakdan ko'rinadi, ikki tomondan ko'rish buni qisman qoplaydi.
- Barcha tashrif buyuruvchilar yuzi saqlanadi: O'zbekiston shaxsga doir ma'lumotlar qonuni bo'yicha rozilik/ogohlantirish va ma'lumotni mamlakat ichida saqlash masalasini yurist bilan aniqlash kerak. Video lokal qoladi; Telegramga rasm yuborish sozlamada o'chiriladigan.

## Tekshirish
- `pytest`: sessiya, zona, jadval, ogohlantirish qoidalari sun'iy treklar bilan. Alohida holatlar: ikki odam ketma-ket va birga kiradi, ikkinchisi oldin chiqadi, kassa oldida bir-birini to'sadi, yuzi ko'rinmaydi, ikki kishi o'xshash kiyingan, yuz kiyim bo'yicha qarorni rad etadi.
- Kiyim bo'yicha tanish: ikki kameradan olingan videoda to'g'ri bog'lanish ulushi (maqsad ≥85%, real videoda aniqlashtiriladi) va har bog'lanishda usul to'g'ri ko'rsatilishi.
- `tools/replay`: yozib olingan videoni qayta o'tkazib, hodisalarni qo'lda belgilangan ro'yxat bilan solishtirish; har hodisa uchun precision/recall.
- Web panelni brauzerda tekshirish (ism o'zgartirish, birlashtirish, jadval, foydalanuvchi yaratish, har URL to'g'ridan-to'g'ri ochilishi, yorug'/qorong'i mavzu, telefon o'lchami).
- Auth testlari: kirmagan foydalanuvchi 401; kuzatuvchi barcha o'zgartiruvchi endpointlarda 403, sahifalarni o'qiy oladi; o'chirilgan foydalanuvchi sessiyasi ishlamaydi; oxirgi admin o'chmaydi.
- Xona chizmasi: kalibrovka xatosi (chizmadagi ma'lum nuqtalar bo'yicha, maqsad ≤15 sm), bo'sh joylar ko'rsatilishi, chizma versiyasi o'zgarganda eski hodisalar buzilmasligi.
- Model solishtirish hisoboti: har vazifa uchun nomzodlar aniqligi va kadr tezligi bir jadvalda.
- Ikki bosqichli tekshiruv: qayta tekshiruvdan keyin soxta hodisalar ulushi qancha kamaygani.
- Telegramga sinov xabari.
- RTX 4090 da yuklama sinovi: 3 oqim katta modellar bilan (maqsad: hamma kamera 25 kadr/s, kadr kechikishi ≤200 ms) va 7 oqim (3 kassa) uchun kengayish imkoni; o'qitish va tahlil bir vaqtda ishlaganda kadr tushib qolmasligi; 24 soat uzluksiz ishlash, GPU harorati nazorati.
- Sessiya: ikki kishi birga kirganda trek ajralishi va yuzsiz sessiyaning kassada yuz bilan bog'lanishi.
- Qabul mezoni (maqsad, real videoda aniqlashtiriladi): kirish/chiqish ≥95%, ishdan tashqari odam ≥95%, qo'l hodisalari ≥80%.
