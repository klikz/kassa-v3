# Kassa v2

Kassa xonasidagi hodisalarni kameralar orqali aniqlab, yozib boradigan dastur.

Aniqlanadigan hodisalar:
- xonaga kirgan har bir odam uchun alohida sessiya;
- mijoz (kirgan odam) stoldan narsa olishi yoki stolga qo'yishi (kassir harakati kuzatilmaydi);
- qo'llar orqali: pul berdi, so'rashdi, boshqa narsa uzatdi;
- ishdan tashqari vaqtda begona odam.

Holati: **1-bosqich (Asos) yozilmoqda**. To'liq reja: [docs/REJA.md](docs/REJA.md). Bosqichlar va tasklar: [docs/tasks/](docs/tasks/README.md).

## Ishga tushirish
```bash
make install    # birinchi marta: Python va frontend kutubxonalari (.env ni .env.example dan to'ldiring)
make start      # barcha xizmatlar: backend + panel (http://127.0.0.1:8800), vision, recorder, Telegram
make stop       # to'xtatish
make status     # holat
```
Batafsil: [docs/ORNATISH.md](docs/ORNATISH.md), qo'llanma: [docs/QOLLANMA.md](docs/QOLLANMA.md).

Asosiy texnologiyalar: Python (FastAPI), PostgreSQL, Redis, React + TypeScript, ONNX Runtime / TensorRT, Ubuntu 26 (Docker'siz, systemd).
