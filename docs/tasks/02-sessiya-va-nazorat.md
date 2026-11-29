# 2-bosqich: Sessiya va nazorat

Maqsad: odamlarni kuzatish, tanish, sessiyalar, ishdan tashqari nazorat va Telegram. Yozib olingan video bilan ishlab chiqiladi.

## [~] T2.1 `vision` jarayoni va kuzatuv
- Odam detektori (boshlang'ich RTMDet) + tana nuqtalari (RTMPose) + ByteTrack, ONNX Runtime TensorRT FP16.
- Bir nechta kamera kadrlari bitta paketda; kassa kameralari 25 kadr/s.
- Natijalar Redis orqali `web` ga, doimiy ma'lumot PostgreSQL'ga.
- Modellar almashtiriladigan interfeys ortida.

**Natija:** 3 ta video fayl bir vaqtda 25 kadr/s da tahlil qilinadi, treklar barqaror.

Holat:
- [x] Modellar `app/vision/models.py` da `Detector` / `PoseModel` interfeyslari ortida; `tools/prepare_models.py` yuklaydi va tayyorlaydi.
- [x] Detektor: YOLOX-X human-art (Apache-2.0). RTMDet ning katta o'lchamlari tayyor ONNX holatida yo'q (faqat nano), shuning uchun boshlang'ich model shu; RTMDet/D-FINE/RT-DETR bilan solishtirish 3-bosqichda. mmdeploy eksportidagi TopK TensorRT'da qurilmaydi, graf NMS dan oldin kesildi, NMS Python'da.
- [x] Poza: RTMPose-x 384x288, barcha kameralarning odamlari bitta paketda (TensorRT dinamik profil 1..32).
- [x] ByteTrack (`app/vision/tracker.py`, o'z amalga oshirish): ikki bosqichli bog'lash, Kalman, yo'qolgan trek 2 s saqlanadi; vaqt soniyada.
- [x] `app/vision/main.py`: Redis (`kassa:vision:<kamera>`, `kassa:vision` kanali, `kassa:vision_status:<kamera>`), `tracks` jadvali.
- [x] RTX 4090, TensorRT FP16: detektor 4.4 ms/kadr, poza ~4 ms (3 kamera birga). 3 ta video fayl va 3 ta jonli kamera bir vaqtda kamera tezligida (20/25 kadr/s) tahlil qilindi, kechikish < 15 ms.
- [ ] Treklar barqarorligi odamlar bor kunduzgi yozuvda tekshiriladi (tungi sinov yozuvida xona bo'sh edi; yolg'on detektsiya bo'lmadi).
- [ ] Kameralar 25 kadr/s ga o'tkazilishi kerak (hozir umumiy va kassir kameralari 20 kadr/s; T3).

## [~] T2.2 Pol xaritasida umumiy trek
- Har kameradagi odam (oyoq nuqtasi) homografiya orqali chizmaga.
- Bir odamni ko'rgan kameralar birlashtiriladi; ochiq sessiyalarga Hungarian bilan biriktirish (joy, vaqt, yo'nalish, bo'y, kiyim, yuz).
- Kassir kamerasidagi mijoz o'rni mijoz joylashuvi uchun asosiy manba.

**Natija:** sun'iy treklar testida ikki odam kesishganda almashib ketmaydi.

Holat:
- [x] `app/logic/fusion.py`: umumiy trek (Kalman x, y, vx, vy, metrda). Har kamera kuzatuvlari umumiy treklarga Hungarian bilan (bitta kameraning ikki kuzatuvi bitta trekka tushmaydi). Narx: bashorat qilingan joyga masofa (yo'nalish va tezlik bashoratda), oldingi bog'lanish chegirmasi, kiyim o'xshashligi (yangi kamera treklari uchun), yuz: boshqa shaxs = taqiq, o'sha shaxs = chegirma. Bir necha kamera o'lchovi noaniqlik bo'yicha og'irlikli o'rtacha.
- [x] Kesishish: bir-biriga 1 m dan yaqin odamlarda kamera treki bog'lanishiga ishonilmaydi (ByteTrack ID almashtirishi mumkin), harakat bashorati hal qiladi.
- [x] O'lchov noaniqligi kamera roli bo'yicha: kassir 0.25 m (mijoz joyi uchun asosiy manba), umumiy 0.4 m, mijoz 0.5 m; oyoq ko'rinmasa x2.
- [x] Oyoq nuqtasi: to'piqlar; stol yoki kadr cheti to'ssa yelka va sondan taxmin (ramka pastiga tayanilmaydi, u stol chetida bo'ladi).
- [x] `vision` ga ulandi (`app/vision/floor.py`): kalibrovka bazadan (faol chizma, pol tekisligi, kadrga nisbiy nuqtalar), trekda `floor` = {gid, x, y}, Redis `kassa:floor` (jonli chizma T2.7 uchun).
- [x] Testlar: ikki odam kesishadi, bir kamerada ID lar almashadi, ikkinchisida trek uziladi; 20 xil shovqinda almashib ketmaydi (0.15 m gacha shovqinda 400 tadan 399). Bitta kamerada trek uzilsa ham to'g'ri ulanadi. Yuz ziddiyati, kiyim hal qiluvchi holat, bazadagi kalibrovka bilan ikki kamera.
- [ ] Bo'y: kamera ichki parametrlari (T3 kalibrovka) bo'lmaguncha ishlatilmaydi.
- [ ] Haqiqiy kalibrovka (T3) va kunduzgi yozuvda tekshirish. Hozir bazada kalibrovka yo'q, vision buni ogohlantiradi va umumiy trekni hisoblamaydi.
- [ ] Sessiyalarga biriktirish T2.5 da (umumiy trek ustida).

## [~] T2.3 Yuz
- YuNet aniqlash, sifat filtri (o'lcham, burilish, xiralik), SFace vektori.
- Bir shaxsga bir nechta vektor; chegara sozlanadi.
- Xodimni kamida 5 rakursda ro'yxatga olish.

**Natija:** yozuvda xodimlar tanilishi va mehmonlarga yangi shaxs ochilishi.

Holat:
- [x] `app/vision/face.py`: YuNet bosh atrofidagi kesmada (320 px ga kattalashtirilib), SFace 128 o'lchamli vektor. Sifat: YuNet ishonchi, yuz o'lchami (min 36 px), xiralik (Laplacian), burilish (yuz nuqtalaridan), nuqtalar geometriyasi. Rakurs avtomatik: old / chap / o'ng / yuqori / past.
- [x] YuNet orqadan ko'ringan boshni ham yuz deb oladi (mijoz kamerasida kassir ensasi 0.76); geometriya tekshiruvi buni rad etadi. RTMPose ko'z nuqtalari orqadan ham yuqori ishonch beradi, shuning uchun ularga tayanilmaydi.
- [x] `app/logic/faces.py`: galereya (har shaxsga bir nechta vektor, shaxs bo'yicha eng yuqori kosinus), umumiy va shaxsga xos chegara, ikkinchi shaxsdan farq (`margin`). Trekda kamida 3 sifatli yuz to'planib, o'rtachasi solishtiriladi; aniq notanish bo'lsa "Mehmon #N", oraliq zonada kutiladi. Ishonchli tanishda yangi rakurs avtomatik qo'shiladi (eng ko'pi 40 ta).
- [x] `vision` ga ulandi (`app/vision/facestage.py`): trekka `person` (ism, `YUZ`, ishonch) Redis'da va `tracks.summary` da. Panelda xodim qo'shilsa galereya darhol qayta yuklanadi (`kassa:faces_version`).
- [x] Sozlamalar: `/settings` da chegaralar, xodim sahifasida shaxsga xos chegara.
- [x] `/staff`, `/staff/:id`: xodim yaratish, rasm yuklash yoki kameradan olish, rakurslar ro'yxati (kamida 5 ta yuz va old, chap, o'ng, yuqoridan), yuzni o'chirish.
- [x] Sinov: kunduzgi suratdan ro'yxatga olingan kassir kassir kamerasida tanildi (0.67, keyin 0.98); notanish yuz uchun yangi mehmon ochilishi va boshqa kamerada o'sha mehmon qayta tanilishi testda.
- [ ] Haqiqiy xodimlarni ro'yxatga olib, kunduzgi yozuvda tanish va mehmon ochilishini tekshirish.
- [x] Kameraga xos tahlil kadri eni (`/settings`: 1280/1920/2560/3840), umumiy kamerada yuz kattaroq chiqishi uchun.
- [ ] Umumiy kamera uchun mos enini odamlar bor kunduzgi yozuvda tanlash (yuz o'lchami va GPU yuklamasi).
- [ ] Chegara (hozir 0.40) o'z videomizda sozlanadi (T3).

## [~] T2.4 Kiyim bo'yicha tanish
- Re-ID vektori (OSNet va OpenVINO re-ID solishtirishga tayyor interfeys), ustki va pastki kiyim rangi, namuna rasmlar.
- Faqat ishonchli bog'lanishda yangi namuna qo'shish.
- Kassa kameralari bilan solishtirishda faqat ustki kiyim.

**Natija:** umumiy kamerada ochilgan sessiya kassa kamerasida kiyim bo'yicha topiladi.

Holat:
- [x] Model `ReidModel` interfeysi ortida (`app/vision/reid.py`). Boshlang'ich: OpenCV Zoo Youtu ReID (Apache-2.0, 768 o'lcham, TensorRT FP16, 16 kesma ~9 ms). OSNet tayyor ONNX va ruxsat beruvchi litsenziyali vaznda topilmadi, OpenVINO re-ID faqat IR formatida; solishtirish va o'z ma'lumotimizda o'qitish 5-bosqichda.
- [x] Har namunada ikkita vektor (butun tana va boshdan songacha ustki qism), ustki va pastki kiyim rang histogrammasi (tus x to'yinganlik + oq/kulrang/qora), rakurs (old / orqa / yon, yelkalar tartibidan), butun tana ko'rinadimi (o'tirgan odamda yo'q), namuna rasm.
- [x] Vektor markazlash: model piyodalarda o'qitilgan, bizning xonada hamma vektor o'xshash. Joyning o'zidan yig'ilgan o'rtacha vektor ayiriladi (Redis'da saqlanadi). Sinov: bir odam umumiy/kassir kamerasida 0.51 → 0.55, fon kesmasi 0.74 → 0.34.
- [x] `app/logic/appearance.py`: profil (12 tagacha namuna, takror olinmaydi, rakurs xilma-xilligi saqlanadi), ball = re-ID ulushi + rang, rang aniq boshqa bo'lsa rad etiladi; kassa kamerasi ishtirok etsa faqat ustki kiyim; eng yaxshi nomzod chegara va ikkinchisidan farq bilan.
- [x] Namuna faqat ishonchli holatda: bir trek ichida, boshqa odam bilan 25% dan ko'p qoplanmagan, kichik emas.
- [x] `vision` ga ulandi (`app/vision/appearancestage.py`): trek profillari boshqa kameralardagi faol va yaqinda (10 daqiqa) tugagan treklar bilan solishtiriladi; bir kamerada bir vaqtdagi treklar nomzod emas. Nomzod yuz bo'yicha tanilgan bo'lsa, trekka o'sha shaxs `KIYIM` usuli bilan biriktiriladi; yuz qarori har doim ustun. Trekda kiyim ranglari Redis va `tracks.summary` da.
- [x] Sozlamalar: `/settings` da kiyim chegaralari (30 s ichida kuchga kiradi).
- [x] Sinov (kechagi suratlardan video, bitta xodim): umumiy kamera treki kassir kamerasi treki bilan 0.92 ball bilan bog'landi (keyingi nomzod 0.69–0.74). Mijoz kamerasida o'sha odam orqadan ko'rinadi, ball 0.54–0.59 (chegara 0.62).
- [ ] Kunduzgi yozuvda bir nechta odam (o'xshash kiyim) bilan sinov, chegarani sozlash (T3).
- [ ] Sessiyaga bog'lash va namunalarni `appearance_samples` ga yozish T2.5 da (jadval sessiyaga bog'langan).

## [~] T2.5 Sessiya menejeri
- Kirish/chiqish umumiy kamerada eshik zonasidan o'tish yo'nalishi bo'yicha.
- Parallel sessiyalar; yuzsiz sessiya kassada mijoz kamerasidagi yuz bilan bog'lanadi.
- Birga kirib keyin ajralganda sessiya bo'linishi; NOANIQ belgisi.
- Qisqa chiqib qaytsa o'sha sessiya davom etadi; "N daqiqa ko'rinmaslik" zaxira usul.
- Har bog'lanishda usul (YUZ, KIYIM, KUZATUV, JOY, QO'LDA, NOANIQ) va ishonch; qayta bog'lash tarixi.

**Natija:** testlar: ketma-ket kirish, birga kirish, ikkinchisi oldin chiqadi, yuzsiz, o'xshash kiyim, yuz kiyim qarorini rad etadi.

Holat:
- [x] `app/logic/sessions.py` (bazaga bog'liq emas): kirish = umumiy trek eshik zonasida paydo bo'ladi yoki eshik chizig'ini ichkariga kesadi; chiqish = tashqariga kesadi yoki eshik zonasida yo'qoladi. Parallel sessiyalar, har biri o'z treklari bilan.
- [x] Qisqa chiqib qaytish: chiqqan sessiya `return_s` (120 s) ichida qaytib kirsa va yuz yoki kiyim mos kelsa davom etadi, aks holda chiqish vaqti bilan yopiladi. Zaxira: `timeout_s` (10 daqiqa) ko'rinmasa oxirgi ko'ringan vaqt bilan yopiladi.
- [x] Xona o'rtasida yo'qolgan trek: sessiya egasiz qoladi, yangi trek egasiz sessiyalarga Hungarian bilan biriktiriladi (yuz, kiyim, joy va vaqt). Nomzodlar farqi kichik bo'lsa `NOANIQ`, nomzodlar ro'yxati saqlanadi.
- [x] Birga kirib keyin ajralganda: faol trek yonida yangi trek paydo bo'lsa sessiya bo'linadi (`split_from`), ikkalasi `NOANIQ`. Kirishi ko'rilmagan odam (masalan tizim ishga tushganda xonada) ham `NOANIQ`.
- [x] Yuzsiz sessiya: mijoz kamerasidagi yuz umumiy trekka qo'shilganda sessiyaga shaxs beriladi. Yuz har doim ustun: trek yuzi sessiya shaxsidan boshqa bo'lsa, kiyim/joy bo'yicha qilingan bog'lanish bekor qilinadi va trek qayta biriktiriladi; tarix (`superseded_by_id`) saqlanadi.
- [x] Bazaga yozish (`app/storage/sessions.py`): `sessions`, `session_links` (usul, ishonch, nomzodlar, dalil: umumiy trek va kamera treklari), `tracks.session_id`, `appearance_samples` (rasm bilan, sessiyaga 12 tagacha), `events` (`session_open`, `session_close`). `vision` qayta ishga tushganda ochiq qolgan sessiyalar yopiladi.
- [x] `vision` ga ulandi (`app/vision/sessionstage.py`): sessiyaning kiyim profili ishonchli bog'lanishlardan yig'iladi; trekda `session` = {id, usul, ishonch}; sessiya yuz bo'yicha tanilgan bo'lsa yuzi ko'rinmagan trekka ham shaxs sessiya usuli bilan beriladi.
- [x] Testlar: ketma-ket kirish, birga kirish, ikkinchisi oldin chiqadi, qisqa chiqib qaytish, yuzsiz, joy bo'yicha qayta bog'lash, o'xshash kiyim (`NOANIQ`), farqli kiyim (`KIYIM`), yuz kiyim qarorini rad etadi, bo'linish, timeout, eshik zonasida yo'qolish, bazaga yozish.
- [ ] Haqiqiy kalibrovka va eshik joyi bilan kunduzgi yozuvda tekshirish (T3); hozir kalibrovka yo'q, sessiyalar hisoblanmaydi.
- [x] Sessiya hodisalari (kirdi/chiqdi) Telegram'ga: faqat shu turni tanlagan chatlarga.

## [x] T2.6 Shaxslar va xodimlar sahifalari
- `/persons`, `/persons/:id`, `/staff`, `/staff/:id`: ism o'zgartirish, rol berish, birlashtirish, rasm yuklash, o'chirish.

**Natija:** dublikat shaxslar birlashtirilganda sessiya va hodisalari ham ko'chadi.

Holat: `/persons` (rol filtri va qidiruv URL'da, belgilab birlashtirish), shaxs sahifasi (ism, rol, izoh, shaxsga xos chegara, yuzlar, rasm yuklash yoki kameradan olish, sessiyalar ro'yxati, dublikatni qidirib birlashtirish, o'chirish). Birlashtirish (`POST /api/persons/{id}/merge`): yuzlar, sessiyalar, bog'lanishlar va hodisalar ko'chadi, manba `merged_into_id` bilan qoladi (tarix), auditga yoziladi, galereya darhol yangilanadi. O'chirish: yuz vektorlari va rasmlari butunlay o'chadi, sessiya va hodisalar qoladi. Testda tekshirilgan.

## [x] T2.7 Jonli kuzatuv sahifasi
- `/live`, `/live/:cameraId`: MJPEG tasvir, ramka, ism, sessiya raqami, `KIYIM 87%` kabi usul belgisi.
- Chizma ustida odamlar real vaqtda.

**Natija:** kechikish ≤1 s, belgilar kuzatuvchi rolida ham ko'rinadi.

Holat: belgilar `vision` da kadrga chiziladi (`app/vision/live.py`), shuning uchun ramka va tasvir doim bir kadrga tegishli. Kadr faqat kamera ko'rilayotganda tayyorlanadi (MJPEG oqimi `kassa:live_watch:<kamera>` ni yangilaydi), eni 960, 10 kadr/s gacha. Ramka rangi usulga qarab (YUZ yashil, KIYIM ko'k, KUZATUV kulrang, NOANIQ sariq), yozuv `Ali · S12 · KIYIM 87%`. `/live`: barcha kameralar, xona chizmasida umumiy treklar (sessiya raqami, usul rangi), hozir ko'rinayotganlar ro'yxati (kiyim ranglari bilan); `/live/:cameraId`: bitta kamera katta. API (`/api/live/cameras`, `/api/live/state`, `/api/live/{id}/mjpeg`) kuzatuvchi roliga ham ochiq, kamera manzili va logini qaytarilmaydi. O'lchov (jonli kameralar): MJPEG ~7 kadr/s, `vision` kechikishi 6 ms.

## [x] T2.8 Sessiyalar va hodisalar sahifalari
- `/sessions/:id`: vaqt chizig'i, qaysi kamerada qaysi usulda tanilgani, solishtirilgan rasmlar.
- `/events`, `/events/:id`: rasm, klip, ishonch, "to'g'ri / noto'g'ri" belgisi, hodisani boshqa sessiyaga ko'chirish (admin).

**Natija:** filtrlar URL'da, havola ulashganda shu ko'rinish ochiladi.

Holat: API `app/web/routes/sessions.py` (`/api/sessions`, `/api/sessions/{id}`, `/api/events`, `/api/events/{id}`, rasm va klip faqat ma'lumotlar papkasidan, `review`, `move`). `/sessions`: holat, noaniq, yuzsiz, sana oralig'i, shaxs filtrlari URL'da, sahifalash. `/sessions/:id`: vaqt chizig'i (bog'lanishlar usul va ishonch bilan, bekor qilinganlari sababi bilan, nomzodlar va ularning kiyim/joy bali, kamera treklari, hodisalar, yopilish sababi), shaxs, bo'linish aloqalari, kiyim namunalari rasmlari. `/events`: tur, holat, belgilangan/belgilanmagan, sana, sessiya, kamera filtrlari URL'da. `/events/:id`: klip, rasm, ishonch, usullar, nomzod sessiyalar, to'g'ri/noto'g'ri (izoh bilan), boshqa sessiyaga ko'chirish, belgilar tarixi; o'zgarishlar auditga yoziladi, kuzatuvchi faqat ko'radi. Testda tekshirilgan.

## [x] T2.9 Ish jadvali va ishdan tashqari nazorat
- `/schedule`: hafta kunlari, soatlar, bayramlar.
- Jadvaldan tashqarida odam: darhol yozuv; bir necha soniya uzluksiz yoki ikki kamerada ko'rinsa va xodim deb tanilmasa ogohlantirish; takroriy xabarlarni cheklash.

**Natija:** jadval va soxta signal filtri testlari.

Holat: `app/logic/schedule.py` (jadval, bayram, ko'chirilgan ish kuni, tungi oraliq; `AfterHoursGuard`: 3 s uzluksiz yoki 2 kamera, 5 s ichida xodim deb tanilmasa ogohlantirish, 10 daqiqa cheklov), API va `/schedule` sahifasi. `vision` ga ulandi (`app/vision/afterhours.py`): jadval bazadan 60 s da bir, kalit umumiy trek (bir odamni ko'rgan kameralar birga) yoki kamera treki; tasdiqlangach `after_hours` hodisasi darhol ramka chizilgan kadr bilan yoziladi, xodim deb tanilmagan odam uchun Telegram ogohlantirish. Jadval kiritilmagan bo'lsa nazorat o'chiq.

## [~] T2.10 Telegram (`notifier`)
- Navbat PostgreSQL'da, internet uzilsa keyin yuboradi.
- Xabarda hodisa, shaxs, usul, ishonch, rasm (rasm yuborish o'chirilishi mumkin).
- `/settings` da bot token (faqat panel orqali), chatlar va hodisa turlari.
- Bot biror chatga qo'shilsa, chat nomi bilan panelda paydo bo'ladi; admin ruxsat beradi/bloklaydi, har chat uchun hodisa turlari va rasm alohida.

**Natija:** sinov xabari keladi; internet uzilib qaytganda navbatdagilar yuboriladi.

Holat:
- [x] Navbat, qayta urinish (15 s → 10 daqiqa), doimiy xatoda `failed`, ovozsiz rejim.
- [x] Token faqat panelda (`.env` dan olib tashlandi), saqlashda `getMe` bilan tekshiriladi, javobda qaytmaydi.
- [x] Chatlar (`telegram_chats`): `getUpdates` orqali bot qo'shilgan/chiqarilgan chatlar, nomi, turi, kim qo'shgani; guruh supergroup'ga aylansa ID yangilanadi. Yangi chat `pending`, xabar faqat `approved` chatlarga.
- [x] Har chat uchun hodisa turlari, rasm, sinov xabari; ruxsat/bloklash/o'chirish auditga yoziladi.
- [ ] Haqiqiy bot bilan sinov (token kiritilgach).
- [x] Hodisa xabari matni (`app/notify/messages.py`, HTML): tur va belgi, vaqt, kassa va kamera, shaxs (rol, sessiya, noaniq), tanish usuli va ishonch, hodisa ishonchi, ishdan tashqari tasdiq sababi, chiqishda xonada bo'lgan vaqt, kamera tiklanganda muammo davomiyligi, "Panelda ochish" havolasi (`/settings` da panel manzili). Ism va nomlar ekranlanadi. Ishdan tashqari, kamera holati va sessiya hodisalari shu orqali; stol hodisalari 4-bosqichda shu funksiyadan foydalanadi.

## [x] T2.11 Kamera salomatligi
- Uzilish, to'silish, kadr qotishi, surilish (kalibrovka nuqtalari joyidan ketsa) hodisalari.

**Natija:** videoni to'xtatish yoki qoplash sinovda hodisa beradi.

Holat: `app/logic/camhealth.py` (har muammo `trigger_s` uzluksiz bo'lsa boshlanadi, `clear_s` yo'qolsa tugaydi): uzilish (ulanmagan yoki 2 s dan beri kadr yo'q, 10 s), qotish (kadrlar aynan bir xil, 15 s; tungi IR yozuvda bo'sh xona farqi 0.04-0.09, chegara 0.01), to'silish (bir tekis tasvir yoki qirralar zichligi odatdagidan 5 baravar kam, 5 s), surilish (tayanch kadr bilan ORB + RANSAC, siljish kadr enining 2% idan ko'p, 30 s; tayanch kalibrovka kadri yoki birinchi kadr). `app/vision/healthstage.py`: kadr kelmasa ham tekshiriladi, `events` ga yoziladi (tiklanganda `ended_at`), shu turni oladigan Telegram chatlariga xabar (uzildi / tiklandi), holat Redis'da va jonli sahifada qizil belgi. Testlar: shovqinli normal kadrlar, qotish va tiklanish, lens yopilishi, kadrning 92% i to'silishi, 5% surilish va kichik tebranish (hodisa yo'q), uzilish; bazaga yozish va Telegram. Haqiqiy 3 ta tungi yozuv va 45 s jonli kameralarda soxta signal yo'q.

## [x] T2.12 Boshqaruv paneli, sozlamalar va audit
- `/`: bugungi sessiyalar, hodisalar, kameralar holati, grafiklar.
- `/settings`: saqlash muddati, chegaralar.
- `/audit`: kim, qachon, nimani o'zgartirdi.

**Natija:** har admin o'zgarishi auditda ko'rinadi.

Holat: `/` (hozir xonada, bugungi sessiyalar, noaniq sessiyalar, belgilanmagan hodisalar; har biri filtrlangan ro'yxatga havola; soat bo'yicha sessiyalar grafigi; kameralar tahlil holati va muammolari; bugungi hodisalar turlari; oxirgi hodisalar). `/settings`: yuz, kiyim, sessiya chegaralari va saqlash muddati (yozuv, klip, kiyim namunalari, treklar, uzoq ko'rinmagan mehmon yuzlari, minimal bo'sh disk); tozalash `recorder` da 10 daqiqada bir (`app/storage/retention.py`). `/audit`: foydalanuvchi, amal, obyekt, sana filtrlari URL'da, tafsilotlar. Test har bir o'zgartiruvchi endpoint `audit()` chaqirishini tekshiradi (yangi endpoint qo'shilsa ham), istisnolar ro'yxati izohli.
