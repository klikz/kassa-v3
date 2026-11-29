# Belgilash yo'riqnomasi (T5.1)

Belgilash Label Studio'da, serverda (ma'lumot tashqariga chiqmaydi), loyiha muhitidan alohida
`uv` muhitida: `deploy/labelstudio.sh`. Vazifalar `uv run python -m tools.label_prep` bilan
tayyorlanadi (`data/labeling/tasks.json`, `labeling_config.xml`).

## Sinflar (qo'l harakati, T5.3)
| Sinf | Qachon | Qachon emas |
|---|---|---|
| `pul_berish` | Bir qo'ldan ikkinchisiga pul o'tdi (bir dona, dasta, buklangan, kaftda yashirilgan) | Pul stolga qo'yildi va keyin olindi (bu `stolga_qoyish` + `stoldan_olish`) |
| `qol_berish` | Qo'l berib ko'rishish, hech narsa o'tmadi | Qo'llar yaqin, lekin tegmadi (`boshqa`) |
| `boshqa_buyum` | Hujjat, telefon, chek, kalit va boshqa buyum qo'ldan qo'lga | Pul (`pul_berish`) |
| `stoldan_olish` | Stol ustidagi buyumni oldi | Faqat tegib qo'ydi, buyum joyida qoldi |
| `stolga_qoyish` | Buyumni stolga qo'yib qo'lni tortdi | — |
| `kassir_tomoni` | Mijoz qo'li stol o'rtasidan kassir tomoniga o'tdi | Kassirning o'z tomonidagi harakati |
| `boshqa` | Yaqin turish, ishora, hech narsa o'tmadi | — |
| `noaniq` | Qo'llar to'silgan, kadr xira, nima bo'lgani ko'rinmaydi | Ko'rinib turgan bo'lsa ham ishonch past bo'lsa — eng yaqin sinfni tanlab izoh yozing |

**Yo'nalish** (`direction`): pul yoki buyum kimdan kimga o'tdi. Ko'rinmasa "aniq emas".

**Vaqt oralig'i** (`segments`): harakat boshlangan (qo'l chiqqan) va tugagan (qo'l qaytgan) kadrlar.
Bir klipda bir nechta harakat bo'lsa har birini alohida belgilang.

## Chegaraviy holatlar
- Pul va hujjat birga uzatilsa: `pul_berish`, izohda "hujjat bilan".
- Uzatish ikki kameraning birida ko'rinsa ham belgilang (qaysi kamerada ko'ringani avtomatik yoziladi).
- Ikki harakat ketma-ket (masalan pul berib, qaytim olish): ikki segment, har biri o'z yo'nalishi bilan.
- Sahnalashtirilgan yozuvdagi oldindan berilgan sinf (taklif) noto'g'ri bo'lsa — tuzating.

## To'plamlar
- Bo'linish train 70% / val 15% / test 15%, sahnalashtirilgan yozuv yoki hodisa bo'yicha (bir
  yozuvning hamma kamera kliplari bir to'plamda).
- **Test to'plami qotirilgan**: `data/labeling/split.json` bir marta yaratiladi va o'zgarmaydi;
  yangi modellar shu to'plamda solishtiriladi (T5.6, `tools.models activate`).
- Operator "noto'g'ri" deb belgilagan hodisalar qiyin namuna sifatida qo'shiladi (T6.3).
