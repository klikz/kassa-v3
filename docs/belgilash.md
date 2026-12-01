# Belgilash yo'riqnomasi (T5.1)

## Qo'l harakati: rasm orqali, panelda (`/labeling`)
Qo'l kontakti hodisasi bo'lganda (ikki odamning qo'llari stol ustida yaqinlashsa) `vision`
avtomatik rasm oladi va **Rasm belgilash** sahifasiga qo'yadi. Rasmda:
- tepada kontakt payti, pastda 0.4 s oldingi va keyingi kadrlar;
- **sariq kontur** - e'tibor beriladigan joy (ikki odamning tirsak va bilaklari atrofi);
- **ko'k** chiziq - kassir qo'li, **to'q sariq** - mijoz qo'li.

Admin rasmni ko'rib bittasini tanlaydi (klaviatura raqamlari bilan tezroq):

| Tugma | Sinf | Qachon | Qachon emas |
|---|---|---|---|
| 1 | Pul berdi (`pul_berish`) | Bir qo'ldan ikkinchisiga pul o'tdi (bir dona, dasta, buklangan, kaftda) | Pul stolga qo'yildi, keyin olindi |
| 2 | So'rashdi (`qol_berish`) | Qo'l berib ko'rishish, hech narsa o'tmadi | Qo'llar yaqin, lekin tegmadi (4) |
| 3 | Boshqa narsa (`boshqa_buyum`) | Hujjat, telefon, chek, kalit va boshqa buyum qo'ldan qo'lga | Pul (1) |
| 4 | Hodisa emas (`hodisa_emas`) | Qo'llar shunchaki yaqin, ishora, hech narsa o'tmadi | — |
| 0 | Yaroqsiz | Qo'llar to'silgan, kadr xira, nima bo'lgani ko'rinmaydi | — |

- Taklif (ko'k belgi) - shu payt sahnalashtirilgan yozuv bo'lsa ssenariy, aks holda model fikri.
  Noto'g'ri bo'lsa e'tibor bermang, o'zingiz ko'rganini tanlang.
- Pul va hujjat birga uzatilsa: "Pul berdi".
- Har hodisa ikki kassa kamerasidan ikkita rasm berishi mumkin: ikkalasini ham belgilang
  (birida ko'rinmasa "Yaroqsiz").
- "Belgilangan" bo'limida oldingi belgilarni ko'rib tuzatish mumkin.
- Maqsad: har sinfga 200+ rasm. Tezroq yig'ish uchun `/staged` da ssenariylarni sahnalashtiring.

Bo'linish (train 70% / val 15% / test 15%) rasm yaratilganda hodisa bo'yicha qotiriladi (bir
hodisaning ikkala rasmi bitta to'plamda); test to'plami o'zgarmaydi, yangi modellar shu to'plamda
solishtiriladi (`tools.models activate`). O'qitish: [oqitish.md](oqitish.md).

### cv_grok rasmlaridan import
`uv run python -m tools.import_cvgrok_hands <cv_grok>/recordings/kassa` eski loyihadagi qo'l
uchrashuvi rasmlaridan namuna qo'shadi (faqat ikki odamning qo'li yaqin kelganlari, belgisiz,
`manba: cv_grok`). Sinov: `--limit 30 --preview <papka>` (bazaga yozmaydi). Qayta ishga tushirilsa
takror qo'shilmaydi.

## Pul va buyum detektori (T5.2)
To'rtburchak bilan belgilash kerak, shuning uchun Label Studio'da (serverda, alohida muhit:
`deploy/labelstudio.sh`): `uv run python -m tools.build_datasets money-frames` hodisa va
sahnalashtirilgan yozuv kliplaridan stol kesimlarini `data/labeling/money/` ga yozadi
(konfiguratsiya `labeling_config.xml`).

| Sinf | Nima |
|---|---|
| `pul` | Kupyura (bitta, dasta, buklangan), tanga |
| `hujjat` | Pasport, chek, qog'oz, daftar |
| `telefon` | Telefon, planshet |
| `boshqa` | Kalit, sumka, kartochka va boshqa buyumlar |

- To'rtburchak buyumni zich o'rab olsin; qisman to'silgan bo'lsa ko'ringan qismini.
- Qo'lda ushlab turilgan buyum ham belgilanadi.
- Juda mayda va aniq bo'lmasa belgilamang (soxta signal o'rgatilmasin).

O'qitish: [oqitish.md](oqitish.md).
