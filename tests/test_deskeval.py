from datetime import UTC, datetime, timedelta

from app.logic.deskeval import Ev, Take, evaluate, to_markdown

T0 = datetime(2026, 12, 1, 10, tzinfo=UTC)


def take(i, sc, note=""):
    s = T0 + timedelta(minutes=i)
    return Take(i, sc, s, s + timedelta(seconds=10), note)


def ev(i, kind, take_i, sec, status="confirmed", roles=("cashier", "customer"), amb=False):
    return Ev(i, kind, T0 + timedelta(minutes=take_i, seconds=sec), status, list(roles), amb)


def test_recall_precision_and_stage2():
    takes = [
        take(0, "money_single"),
        take(1, "handshake"),
        take(2, "near_no_contact"),
        take(3, "desk_take", "mijoz oladi"),
        take(4, "desk_put"),
        take(5, "desk_cross"),
    ]
    events = [
        ev(1, "money_transfer", 0, 3, status="changed"),  # 2-bosqich turini aniqladi
        ev(2, "hand_contact", 1, 4, status="rejected"),  # to'g'ri, lekin 2-bosqich rad etdi
        ev(3, "hand_contact", 2, 5, status="rejected"),  # soxta, rad etildi
        ev(4, "desk_take", 3, 8, roles=("customer",)),
        ev(5, "desk_take", 4, 9, status="rejected", roles=("cashier",)),  # qo'yish: soxta
        ev(6, "desk_cross", 5, 2, roles=("customer",)),
        ev(9, "desk_put", 4, 6, roles=("customer",)),
        ev(7, "hand_contact", 30, 0),  # hech qaysi yozuvda emas: hisobga olinmaydi
        ev(8, "hand_contact", 0, 10.5, roles=("cashier", "cashier")),  # zaxira ichida
    ]
    r = evaluate(takes, events)
    hc = r["kinds"]["hand_contact"]
    assert hc["stage1"] == {
        "positives": 2,
        "found": 2,
        "recall": 1.0,
        "events": 4,
        "false": 1,
        "precision": 0.75,
    }
    assert hc["stage2"]["found"] == 1 and hc["stage2"]["false"] == 0
    assert hc["false_reduction"] == 1.0 and hc["lost_true"] == 1
    dt = r["kinds"]["desk_take"]
    assert dt["stage1"]["precision"] == 0.5 and dt["stage2"]["precision"] == 1.0
    assert r["kinds"]["desk_cross"]["stage2"]["recall"] == 1.0
    # qo'l egasi: kontaktda 3 ta hodisa, bittasida ikkalasi kassir
    assert r["owner"]["hand_contact"] == {
        "events": 3,
        "correct": 2,
        "ambiguous": 0,
        "accuracy": 0.667,
    }
    assert r["owner"]["desk_take"]["accuracy"] == 1.0
    assert r["kinds"]["desk_put"]["stage2"]["recall"] == 1.0
    # turi: pul yozuvida money_transfer to'g'ri, ikkinchi kontakt turi aniqlanmagan
    assert r["hand_type"] == {"events": 2, "correct": 1, "accuracy": 0.5}
    assert r["scenarios"]["near_no_contact"]["with"] == {"hand_contact": 1}
    md = to_markdown(r, "Sinov")
    assert "Qo'l kontakti" in md and "100%" in md


def test_unknown_owner_and_ambiguous():
    takes = [take(0, "desk_take"), take(1, "money_stack")]
    events = [ev(1, "desk_take", 0, 5, roles=(None,)), ev(2, "hand_contact", 1, 5, amb=True)]
    r = evaluate(takes, events)
    assert r["owner"]["desk_take"] == {
        "events": 1,
        "correct": 0,
        "ambiguous": 0,
        "accuracy": 0.0,
    }  # egasi aniqlanmagan
    assert r["owner"]["hand_contact"]["ambiguous"] == 1
    assert r["kinds"]["desk_cross"]["stage1"]["recall"] is None
