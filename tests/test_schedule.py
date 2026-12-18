from datetime import date, datetime, time

from app.logic.schedule import (
    AfterHoursConfig,
    AfterHoursGuard,
    HolidayRule,
    Interval,
    is_work_time,
)

WEEK = [Interval(d, time(9), time(18)) for d in range(5)] + [Interval(5, time(10), time(14))]


def test_regular_week():
    assert is_work_time(datetime(2026, 11, 30, 10, 0), WEEK, [])  # dushanba
    assert not is_work_time(datetime(2026, 11, 30, 18, 0), WEEK, [])  # tugash vaqti kirmaydi
    assert not is_work_time(datetime(2026, 11, 30, 8, 59), WEEK, [])
    assert is_work_time(datetime(2026, 11, 28, 13, 59), WEEK, [])  # shanba
    assert not is_work_time(datetime(2026, 11, 29, 12, 0), WEEK, [])  # yakshanba


def test_holidays_and_moved_workday():
    moved = HolidayRule(date(2026, 12, 13), is_workday=True, start=time(9), end=time(13))
    hol = [HolidayRule(date(2026, 12, 8)), moved]
    assert not is_work_time(datetime(2026, 12, 8, 12, 0), WEEK, hol)  # seshanba, bayram
    assert is_work_time(datetime(2026, 12, 13, 12, 0), WEEK, hol)  # yakshanba, ish kuni
    assert not is_work_time(datetime(2026, 12, 13, 14, 0), WEEK, hol)


def test_overnight_interval():
    night = [Interval(4, time(22), time(6))]  # juma 22:00 – shanba 06:00
    assert is_work_time(datetime(2026, 12, 4, 23, 0), night, [])
    assert is_work_time(datetime(2026, 12, 5, 5, 59), night, [])
    assert not is_work_time(datetime(2026, 12, 5, 6, 0), night, [])


def test_flicker_is_filtered():
    g = AfterHoursGuard(AfterHoursConfig(min_visible_s=3, staff_grace_s=5))
    # 1 soniya ko'rinib yo'qolgan "soya"
    for i in range(10):
        assert not g.observe("t1", "cam-general", 100 + i * 0.1).record


def test_continuous_person_recorded_then_alerted_once():
    g = AfterHoursGuard(AfterHoursConfig(min_visible_s=3, staff_grace_s=5, cooldown_s=600))
    decisions = [g.observe("t1", "cam-general", 100 + i * 0.2) for i in range(40)]
    rec = [i for i, d in enumerate(decisions) if d.record]
    alerts = [i for i, d in enumerate(decisions) if d.alert]
    assert rec == [15]  # 3 s dan keyin bir marta
    assert alerts == [25]  # 5 s dan keyin bir marta
    # boshqa odam darhol ham cooldown tufayli xabar bermaydi
    later = [g.observe("t2", "cam-general", 110 + i * 0.2) for i in range(40)]
    assert not any(d.alert for d in later) and any(d.record for d in later)


def test_two_cameras_confirm_immediately():
    g = AfterHoursGuard()
    g.observe("t1", "cam-general", 100.0)
    assert g.observe("t1", "cam-k1-cashier", 100.1).record


def test_staff_is_alerted_but_not_intruder():
    """Ishdan tashqari vaqtda xodim haqida ham xabar ketadi, lekin u begona emas (sessiyasiz)."""
    g = AfterHoursGuard(AfterHoursConfig(min_visible_s=1, staff_grace_s=3))
    ds = [g.observe("t1", "cam-general", 100 + i * 0.2, is_staff=i == 8) for i in range(40)]
    assert any(d.record for d in ds)
    assert sum(d.alert for d in ds) == 1 and not any(d.intruder for d in ds)


def test_every_person_alerted_by_default():
    g = AfterHoursGuard(AfterHoursConfig(min_visible_s=3, staff_grace_s=5))
    first = [g.observe("t1", "cam-general", 100 + i * 0.2) for i in range(40)]
    later = [g.observe("t2", "cam-general", 110 + i * 0.2) for i in range(40)]
    assert sum(d.alert for d in first) == 1 and sum(d.alert for d in later) == 1


def test_static_object_needs_movement_on_single_camera():
    g = AfterHoursGuard(AfterHoursConfig(min_visible_s=3, staff_grace_s=5))
    ds = [g.observe("t1", "cam-k1-cashier", 100 + i * 0.2, moved=False) for i in range(60)]
    assert not any(d.record or d.alert for d in ds)
    # bir marta qimirlasa - tasdiq (birinchi ko'rinishdan hisoblanadi)
    assert g.observe("t1", "cam-k1-cashier", 112.0, moved=True).record
    # ikki kamerada ko'rinish harakatsiz ham tasdiq
    g.observe("t2", "cam-general", 200.0, moved=False)
    assert g.observe("t2", "cam-k1-cashier", 200.1, moved=False).record
