"""Ish jadvali va ishdan tashqari nazorat qoidalari.

Jadval: hafta kuni bo'yicha bir nechta oraliq (masalan 09:00–13:00, 14:00–18:00).
Bayram: shu kuni ishlanmaydi; yoki ko'chirilgan ish kuni (o'z soatlari bilan).
Tungi oraliq (masalan 22:00–06:00) ham qo'llab-quvvatlanadi: tugash vaqti boshlanishidan
kichik bo'lsa ertasi kunga o'tadi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta


@dataclass(frozen=True)
class Interval:
    weekday: int  # 0=dushanba
    start: time
    end: time


@dataclass(frozen=True)
class HolidayRule:
    day: date
    is_workday: bool = False
    start: time | None = None
    end: time | None = None


def _day_intervals(d: date, weekly: list[Interval], holidays: dict[date, HolidayRule]):
    h = holidays.get(d)
    if h is not None:
        if h.is_workday and h.start and h.end:
            return [(h.start, h.end)]
        if h.is_workday:  # soat berilmagan ko'chirilgan ish kuni: odatiy dushanba jadvali
            return [(i.start, i.end) for i in weekly if i.weekday == 0]
        return []
    return [(i.start, i.end) for i in weekly if i.weekday == d.weekday()]


def is_work_time(at: datetime, weekly: list[Interval], holidays: list[HolidayRule]) -> bool:
    hmap = {h.day: h for h in holidays}
    t = at.time()
    for start, end in _day_intervals(at.date(), weekly, hmap):
        if start <= end and start <= t < end:
            return True
        if start > end and t >= start:  # tungi oraliq, bugungi qismi
            return True
    yesterday = at.date() - timedelta(days=1)
    # kechagi tungi oraliqning davomi
    return any(start > end and t < end for start, end in _day_intervals(yesterday, weekly, hmap))


@dataclass
class AfterHoursConfig:
    min_visible_s: float = 3.0  # bitta kamerada uzluksiz ko'rinish
    staff_grace_s: float = 5.0  # shu vaqt ichida xodim deb tanilmasa ogohlantirish
    # ogohlantirishlar orasidagi eng kam oraliq (0: har odamga alohida xabar, takror yo'q)
    cooldown_s: float = 0.0
    max_gap_s: float = 1.0  # shundan uzun uzilish "uzluksiz" ko'rinishni buzadi
    # bitta kamerada tasdiq uchun ramka markazi kamida shuncha siljishi kerak (ramka balandligi
    # ulushi): qimirlamaydigan narsa (tungi IR da stol, stul, kiyim) odam deb olinsa, treki
    # uzilib-qayta ochilgani sari har gal yangi hodisa bo'lardi; haqiqiy odam xonaga yurib kiradi
    min_move: float = 0.15


@dataclass
class _Track:
    first_seen: float
    last_seen: float
    cameras: dict[str, float] = field(default_factory=dict)  # kamera -> oxirgi ko'rilgan vaqt
    staff: bool = False
    recorded: bool = False
    alerted: bool = False
    intruded: bool = False
    moved: bool = False


@dataclass
class Decision:
    record: bool = False  # hodisa sifatida yozish (darhol, tasdiqlangan ko'rinish)
    alert: bool = False  # Telegram ogohlantirish
    reason: str = ""
    intruder: bool = False  # kutish muddatidan keyin ham xodim emas (trekka bir marta)


class AfterHoursGuard:
    """Ishdan tashqari vaqtda ko'ringan odamlar bo'yicha qaror.

    Soxta signalni kamaytirish: odam `min_visible_s` uzluksiz ko'rinishi va qimirlagan bo'lishi
    (`moved`: ramka `min_move` dan ko'p siljigan) yoki bir vaqtda ikki xil kamerada ko'rinishi
    kerak (soya, chiroq, hasharot, odamga o'xshagan qo'zg'almas narsa filtrlanadi).
    Tasdiqlangan har odamga `staff_grace_s` dan keyin bitta ogohlantirish beriladi (xodim deb
    tanilgan bo'lsa ham: ishdan tashqari vaqtdagi hamma narsa yuboriladi, xabarda kimligi
    ko'rinadi). Xodim deb tanilmagani esa begona (`intruder`): unga sessiya ochiladi.
    `cooldown_s` > 0 bo'lsa ogohlantirishlar shu oraliq bilan cheklanadi.
    """

    def __init__(self, cfg: AfterHoursConfig | None = None) -> None:
        self.cfg = cfg or AfterHoursConfig()
        self.tracks: dict[str, _Track] = {}
        self._last_alert: float | None = None

    def observe(
        self, track_id: str, camera_id: str, ts: float, is_staff: bool = False, moved: bool = True
    ) -> Decision:
        c = self.cfg
        tr = self.tracks.get(track_id)
        if tr is None or ts - tr.last_seen > c.max_gap_s:
            tr = _Track(first_seen=ts, last_seen=ts)
            if track_id in self.tracks:  # uzilishdan keyin: holatni saqlab, vaqtni qayta boshlash
                old = self.tracks[track_id]
                tr.staff, tr.recorded, tr.alerted = old.staff, old.recorded, old.alerted
                tr.intruded, tr.moved = old.intruded, old.moved
            self.tracks[track_id] = tr
        tr.last_seen = ts
        tr.cameras[camera_id] = ts
        tr.staff = tr.staff or is_staff
        tr.moved = tr.moved or moved
        d = Decision()
        multi = sum(1 for t in tr.cameras.values() if ts - t <= c.max_gap_s) >= 2
        confirmed = multi or (tr.moved and ts - tr.first_seen >= c.min_visible_s)
        if not confirmed:
            return d
        if not tr.recorded:
            tr.recorded = True
            d.record = True
            d.reason = "ikki kamerada" if multi else f"{c.min_visible_s:g} s uzluksiz"
        if not tr.staff and not tr.intruded and ts - tr.first_seen >= c.staff_grace_s:
            tr.intruded = d.intruder = True
        if tr.alerted:
            return d
        cooled = self._last_alert is None or ts - self._last_alert >= c.cooldown_s
        if ts - tr.first_seen >= c.staff_grace_s and cooled:
            tr.alerted = True
            self._last_alert = ts
            d.alert = True
            d.reason = d.reason or ("xodim" if tr.staff else "xodim deb tanilmadi")
        return d

    def forget_older_than(self, ts: float, age_s: float = 60.0) -> None:
        for k in [k for k, t in self.tracks.items() if ts - t.last_seen > age_s]:
            del self.tracks[k]
