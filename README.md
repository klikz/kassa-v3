# Kassa v3

Kassa xonasidagi hodisalarni kameralar orqali aniqlab, Telegramga yuboradigan dastur. Ikki loyiha
birlashtirilgan:
- **kassa-v2** dan: panel, kameralar, xona chizmasi va kalibrovka, yuz va kiyim bo'yicha tanish;
- **cv_grok** dan: hodisa dvigateli (qo'llar uchrashuvi, salomlashish, stoldan olish) va Telegram
  xabarlari ko'rinishi.

Aniqlanadigan hodisalar: qo'llar uchrashuvi (pul / salomlashish / boshqa deb belgilanadi), stoldan
olish va stol orqali o'tkazish, kassir tomoniga o'tish, begona odam kassir joyida, ishdan tashqari
vaqtda odam. Har mijoz uchun alohida sessiya, bir nechta kassa. Hodisasiz tashrifdan bazada hech
narsa qolmaydi.

**Ubuntu'da o'rnatish va sinov: [docs/UBUNTU.md](docs/UBUNTU.md).** Windows'da ishlatilmaydi.

```
kameralar -> vision  detektor, poza, yuz, kiyim, pol xaritasi, barmoq nuqtalari (RTMW)
               |     perception log (DATA_DIR/plog) va hodisa kadrlari
               v
             desk    har kassaga bitta: sessiya, qo'l uchrashuvi, stol, pul/salomlashish taxmini
               |     PostgreSQL
               v
       notifier (Telegram, belgi tugmalari)   web (panel)   recorder (video)
```

| Papka | Nima |
|---|---|
| `app/desk/` | hodisa dvigateli (`candidates`, `session`, `judge`, `hands`, `plog`, `desk_watch` cv_grok dan) |
| `app/vision/` | kameralar tahlili, perception log (`plogstage.py`), vaqtinchalik mehmonlar (`guests.py`) |
| `app/notify/` | Telegram xulosasi (`sessionfeed.py`) va tugmalar (`labels.py`) |
| `app/hoi/`, `train/handclip.py` | qo'shimcha nomzodlar: HOI-DETR (soya), V-JEPA |
| `tools/desk_replay.py`, `tools/replay_check.py`, `tools/compare_models.py` | sozlash va o'lchash |

```bash
make install    # birinchi marta: Python va frontend kutubxonalari (.env ni .env.example dan to'ldiring)
make start      # web (http://127.0.0.1:8801), vision, desk, recorder, notifier
make stop       # to'xtatish
make test       # testlar
```
Batafsil: [docs/ORNATISH.md](docs/ORNATISH.md), qo'llanma: [docs/QOLLANMA.md](docs/QOLLANMA.md).
