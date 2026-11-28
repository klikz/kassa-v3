# 2-bosqich: Sessiya va nazorat

Maqsad: odamlarni kuzatish, tanish, sessiyalar, ishdan tashqari nazorat va Telegram. Yozib olingan video bilan ishlab chiqiladi.

## [ ] T2.1 `vision` jarayoni va kuzatuv
- Odam detektori (boshlang'ich RTMDet) + tana nuqtalari (RTMPose) + ByteTrack, ONNX Runtime TensorRT FP16.
- Bir nechta kamera kadrlari bitta paketda; kassa kameralari 25 kadr/s.
- Natijalar Redis orqali `web` ga, doimiy ma'lumot PostgreSQL'ga.
- Modellar almashtiriladigan interfeys ortida.

**Natija:** 3 ta video fayl bir vaqtda 25 kadr/s da tahlil qilinadi, treklar barqaror.

## [ ] T2.2 Pol xaritasida umumiy trek
- Har kameradagi odam (oyoq nuqtasi) homografiya orqali chizmaga.
- Bir odamni ko'rgan kameralar birlashtiriladi; ochiq sessiyalarga Hungarian bilan biriktirish (joy, vaqt, yo'nalish, bo'y, kiyim, yuz).
- Kassir kamerasidagi mijoz o'rni mijoz joylashuvi uchun asosiy manba.

**Natija:** sun'iy treklar testida ikki odam kesishganda almashib ketmaydi.

## [ ] T2.3 Yuz
- YuNet aniqlash, sifat filtri (o'lcham, burilish, xiralik), SFace vektori.
- Bir shaxsga bir nechta vektor; chegara sozlanadi.
- Xodimni kamida 5 rakursda ro'yxatga olish.

**Natija:** yozuvda xodimlar tanilishi va mehmonlarga yangi shaxs ochilishi.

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
- `/settings` da token, chat va hodisa turlari.

**Natija:** sinov xabari keladi; internet uzilib qaytganda navbatdagilar yuboriladi.

Holat: navbat, qayta urinish (15 s → 10 daqiqa), doimiy xatoda `failed`, ovozsiz rejim, hodisa turlari filtri, `/settings` (token faqat yoziladi, ko'rsatilmaydi), sinov tugmasi tayyor; uzilish testlari soxta tarmoq bilan o'tdi. **Qolgan:** haqiqiy bot token bilan sinov xabari va hodisa xabari matni (shaxs, usul, ishonch) hodisalar tayyor bo'lgach.

## [ ] T2.11 Kamera salomatligi
- Uzilish, to'silish, kadr qotishi, surilish (kalibrovka nuqtalari joyidan ketsa) hodisalari.

**Natija:** videoni to'xtatish yoki qoplash sinovda hodisa beradi.

## [ ] T2.12 Boshqaruv paneli, sozlamalar va audit
- `/`: bugungi sessiyalar, hodisalar, kameralar holati, grafiklar.
- `/settings`: saqlash muddati, chegaralar.
- `/audit`: kim, qachon, nimani o'zgartirdi.

**Natija:** har admin o'zgarishi auditda ko'rinadi.
