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

## [ ] T2.2 Pol xaritasida umumiy trek
- Har kameradagi odam (oyoq nuqtasi) homografiya orqali chizmaga.
- Bir odamni ko'rgan kameralar birlashtiriladi; ochiq sessiyalarga Hungarian bilan biriktirish (joy, vaqt, yo'nalish, bo'y, kiyim, yuz).
- Kassir kamerasidagi mijoz o'rni mijoz joylashuvi uchun asosiy manba.

**Natija:** sun'iy treklar testida ikki odam kesishganda almashib ketmaydi.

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
- [ ] Tahlil kadri o'lchami: 1920 kenglikda umumiy kamerada yuz ~30 px (chegaradan past). Umumiy kamera uchun 2560–3840 kenglik yoki yuzni asl o'lchamdagi kadrdan olish 3-bosqichda o'lchanadi.
- [ ] Chegara (hozir 0.40) o'z videomizda sozlanadi (T3).

## [ ] T2.4 Kiyim bo'yicha tanish
- Re-ID vektori (OSNet va OpenVINO re-ID solishtirishga tayyor interfeys), ustki va pastki kiyim rangi, namuna rasmlar.
- Faqat ishonchli bog'lanishda yangi namuna qo'shish.
- Kassa kameralari bilan solishtirishda faqat ustki kiyim.

**Natija:** umumiy kamerada ochilgan sessiya kassa kamerasida kiyim bo'yicha topiladi.

## [ ] T2.5 Sessiya menejeri
- Kirish/chiqish umumiy kamerada eshik zonasidan o'tish yo'nalishi bo'yicha.
- Parallel sessiyalar; yuzsiz sessiya kassada mijoz kamerasidagi yuz bilan bog'lanadi.
- Birga kirib keyin ajralganda sessiya bo'linishi; NOANIQ belgisi.
- Qisqa chiqib qaytsa o'sha sessiya davom etadi; "N daqiqa ko'rinmaslik" zaxira usul.
- Har bog'lanishda usul (YUZ, KIYIM, KUZATUV, JOY, QO'LDA, NOANIQ) va ishonch; qayta bog'lash tarixi.

**Natija:** testlar: ketma-ket kirish, birga kirish, ikkinchisi oldin chiqadi, yuzsiz, o'xshash kiyim, yuz kiyim qarorini rad etadi.

## [ ] T2.6 Shaxslar va xodimlar sahifalari
- `/persons`, `/persons/:id`, `/staff`, `/staff/:id`: ism o'zgartirish, rol berish, birlashtirish, rasm yuklash, o'chirish.

**Natija:** dublikat shaxslar birlashtirilganda sessiya va hodisalari ham ko'chadi.

## [ ] T2.7 Jonli kuzatuv sahifasi
- `/live`, `/live/:cameraId`: MJPEG tasvir, ramka, ism, sessiya raqami, `KIYIM 87%` kabi usul belgisi.
- Chizma ustida odamlar real vaqtda.

**Natija:** kechikish ≤1 s, belgilar kuzatuvchi rolida ham ko'rinadi.

## [ ] T2.8 Sessiyalar va hodisalar sahifalari
- `/sessions/:id`: vaqt chizig'i, qaysi kamerada qaysi usulda tanilgani, solishtirilgan rasmlar.
- `/events`, `/events/:id`: rasm, klip, ishonch, "to'g'ri / noto'g'ri" belgisi, hodisani boshqa sessiyaga ko'chirish (admin).

**Natija:** filtrlar URL'da, havola ulashganda shu ko'rinish ochiladi.

## [x] T2.9 Ish jadvali va ishdan tashqari nazorat
- `/schedule`: hafta kunlari, soatlar, bayramlar.
- Jadvaldan tashqarida odam: darhol yozuv; bir necha soniya uzluksiz yoki ikki kamerada ko'rinsa va xodim deb tanilmasa ogohlantirish; takroriy xabarlarni cheklash.

**Natija:** jadval va soxta signal filtri testlari.

Holat: `app/logic/schedule.py` (jadval, bayram, ko'chirilgan ish kuni, tungi oraliq; `AfterHoursGuard`: 3 s uzluksiz yoki 2 kamera, 5 s ichida xodim deb tanilmasa ogohlantirish, 10 daqiqa cheklov), API va `/schedule` sahifasi. `vision` jarayoniga ulanishi T2.1/T2.5 da, xabar yuborish T2.10 da.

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
- [ ] Hodisa xabari matni (shaxs, usul, ishonch) hodisalar tayyor bo'lgach.

## [ ] T2.11 Kamera salomatligi
- Uzilish, to'silish, kadr qotishi, surilish (kalibrovka nuqtalari joyidan ketsa) hodisalari.

**Natija:** videoni to'xtatish yoki qoplash sinovda hodisa beradi.

## [ ] T2.12 Boshqaruv paneli, sozlamalar va audit
- `/`: bugungi sessiyalar, hodisalar, kameralar holati, grafiklar.
- `/settings`: saqlash muddati, chegaralar.
- `/audit`: kim, qachon, nimani o'zgartirdi.

**Natija:** har admin o'zgarishi auditda ko'rinadi.
