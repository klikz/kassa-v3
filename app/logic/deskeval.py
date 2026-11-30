"""Stol hodisalarini sahnalashtirilgan yozuvlar bo'yicha baholash (T4.1-T4.5).

Sahnalashtirilgan yozuv (T3.6) paytida `vision` jonli ishlaydi va stol hodisalarini bazaga
yozadi. Har yozuv ssenariysi qaysi hodisa kutilishini bildiradi:

- pul berish, qo'l berish, hujjat, telefon -> `hand_contact` (T4.3: hammasi topilishi kerak);
- `near_no_contact` (kontaktsiz yaqin turish) -> hech qanday hodisa kutilmaydi (soxta signal);
- `desk_take` -> `desk_take`, `desk_put` -> `desk_put` (T4.2, faqat mijoz),
  `desk_cross` -> `desk_cross` (T4.4).

Hodisa yozuv oralig'iga (`pad_s` zaxira bilan) tushsa, o'sha yozuvga tegishli hisoblanadi.
O'lchovlar har hodisa turi bo'yicha:
- recall: shu tur kutilgan yozuvlardan nechtasida hodisa topildi;
- precision: yozuvlar ichidagi shu turdagi hodisalardan nechtasi kutilgan yozuvda;
- 1-bosqich (barcha hodisalar) va 2-bosqich (tasdiqlanganlar) alohida -> soxta hodisalar qancha
  kamaygani va qancha to'g'ri hodisa yo'qotilgani (T4.5).
Qo'l egasi (T4.1): kutilgan rollar bilan solishtiriladi: kontaktda {kassir, mijoz}, kassir
tomoniga o'tish, stoldan olish va stolga qo'yishda mijoz.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

KINDS = ("hand_contact", "desk_take", "desk_put", "desk_cross")
EXPECTED: dict[str, str | None] = {
    "money_single": "hand_contact",
    "money_stack": "hand_contact",
    "money_folded": "hand_contact",
    "handshake": "hand_contact",
    "document": "hand_contact",
    "phone": "hand_contact",
    "near_no_contact": None,
    "desk_take": "desk_take",
    "desk_put": "desk_put",
    "desk_cross": "desk_cross",
}


# qo'l kontakti 2-bosqichda aniq turga o'zgaradi; ssenariy bo'yicha kutilgan tur
HAND_TYPES = ("money_transfer", "handshake", "item_transfer")
EXPECTED_HAND_TYPE = {"money_single": "money_transfer", "money_stack": "money_transfer",
                      "money_folded": "money_transfer", "handshake": "handshake",
                      "document": "item_transfer", "phone": "item_transfer"}  # fmt: skip


@dataclass
class Take:
    id: int
    scenario: str
    start: datetime
    end: datetime
    note: str = ""


@dataclass
class Ev:
    id: int
    kind: str
    at: datetime
    status: str  # pending | confirmed | rejected | changed
    roles: list[str | None] = field(default_factory=list)
    ambiguous: bool = False
    subtype: str | None = None  # qo'l kontakti uchun aniqlangan tur (money_transfer, ...)

    def __post_init__(self) -> None:
        if self.kind in HAND_TYPES:  # aniq turga o'zgargan qo'l kontakti
            self.kind, self.subtype = "hand_contact", self.kind


def expected_roles(take: Take, kind: str) -> set[str] | None:
    """Kutilgan qo'l egalari (rollar to'plami) yoki None (noma'lum, baholanmaydi)."""
    if kind == "hand_contact":
        return {"cashier", "customer"}
    if kind in ("desk_cross", "desk_take", "desk_put"):
        return {"customer"}
    return None


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 3) if b else None


def assign(takes: list[Take], events: list[Ev], pad_s: float = 1.0) -> dict[int, list[Ev]]:
    """Hodisa -> yozuv (oralig'iga tushgan, bir nechta bo'lsa o'rtasiga eng yaqini)."""
    pad = timedelta(seconds=pad_s)
    out: dict[int, list[Ev]] = defaultdict(list)
    for e in events:
        cands = [t for t in takes if t.start - pad <= e.at <= t.end + pad]
        if not cands:
            continue
        t = min(cands, key=lambda t: abs((t.start + (t.end - t.start) / 2 - e.at).total_seconds()))
        out[t.id].append(e)
    return out


def evaluate(takes: list[Take], events: list[Ev], pad_s: float = 1.0) -> dict[str, Any]:
    takes = [t for t in takes if t.scenario in EXPECTED]
    by_take = assign(takes, events, pad_s)
    stages = {"stage1": lambda e: True, "stage2": lambda e: e.status in ("confirmed", "changed")}
    res: dict[str, Any] = {"takes": len(takes), "kinds": {}, "scenarios": {}, "owner": {}}
    for kind in KINDS:
        row: dict[str, Any] = {}
        positives = [t for t in takes if EXPECTED[t.scenario] == kind]
        for st, keep in stages.items():
            tp_takes = sum(
                1 for t in positives if any(e.kind == kind and keep(e) for e in by_take[t.id])
            )
            evs = [(t, e) for t in takes for e in by_take[t.id] if e.kind == kind and keep(e)]
            correct = sum(1 for t, _ in evs if EXPECTED[t.scenario] == kind)
            row[st] = {
                "positives": len(positives),
                "found": tp_takes,
                "recall": _ratio(tp_takes, len(positives)),
                "events": len(evs),
                "false": len(evs) - correct,
                "precision": _ratio(correct, len(evs)),
            }
        f1, f2 = row["stage1"]["false"], row["stage2"]["false"]
        row["false_reduction"] = _ratio(f1 - f2, f1)
        row["lost_true"] = row["stage1"]["found"] - row["stage2"]["found"]
        res["kinds"][kind] = row
    # qo'l harakati turi (pul / so'rashish / boshqa narsa): tasdiqlangan kontaktlarda
    n = ok = 0
    for t in takes:
        want = EXPECTED_HAND_TYPE.get(t.scenario)
        if want is None:
            continue
        for e in by_take[t.id]:
            if e.kind == "hand_contact" and stages["stage2"](e):
                n += 1
                ok += int(e.subtype == want)
    res["hand_type"] = {"events": n, "correct": ok, "accuracy": _ratio(ok, n)}
    # ssenariy bo'yicha: necha yozuvda qaysi tur hodisalar chiqdi
    for sc in sorted({t.scenario for t in takes}):
        ts = [t for t in takes if t.scenario == sc]
        counts: dict[str, int] = defaultdict(int)
        for t in ts:
            for kind in {e.kind for e in by_take[t.id]}:
                counts[kind] += 1
        res["scenarios"][sc] = {"takes": len(ts), "expected": EXPECTED[sc], "with": dict(counts)}
    # qo'l egasi (T4.1): kutilgan turdagi hodisalarda rollar mosligi
    for kind in KINDS:
        n = ok = amb = 0
        for t in takes:
            if EXPECTED[t.scenario] != kind:
                continue
            want = expected_roles(t, kind)
            if want is None:
                continue
            for e in by_take[t.id]:
                if e.kind != kind:
                    continue
                n += 1
                if e.ambiguous:
                    amb += 1
                    continue
                got = {r for r in e.roles if r}
                ok += int(got == want if kind == "hand_contact" else bool(got) and got <= want)
        res["owner"][kind] = {"events": n, "correct": ok, "ambiguous": amb,
                              "accuracy": _ratio(ok, n)}  # fmt: skip
    return res


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{v * 100:.0f}%"


def to_markdown(res: dict[str, Any], title: str) -> str:
    names = {"hand_contact": "Qo'l kontakti", "desk_take": "Stoldan olish",
             "desk_put": "Stolga qo'yish",
             "desk_cross": "Kassir tomoniga o'tish"}  # fmt: skip
    lines = [f"# {title}", "", f"Baholangan yozuvlar: {res['takes']}.", "",
             "## Hodisalar (1-bosqich -> 2-bosqich)", "",
             "| Tur | Kutilgan yozuv | Topildi (1 / 2) | Recall (1 / 2) | Hodisalar (1 / 2) "
             "| Soxta (1 / 2) | Precision (1 / 2) | Soxta kamaydi | Yo'qotilgan to'g'ri |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for kind, r in res["kinds"].items():
        a, b = r["stage1"], r["stage2"]
        lines.append(
            f"| {names[kind]} | {a['positives']} | {a['found']} / {b['found']} | "
            f"{_pct(a['recall'])} / {_pct(b['recall'])} | {a['events']} / {b['events']} | "
            f"{a['false']} / {b['false']} | {_pct(a['precision'])} / {_pct(b['precision'])} | "
            f"{_pct(r['false_reduction'])} | {r['lost_true']} |"
        )
    ht = res["hand_type"]
    lines += ["", "## Qo'l harakati turi (pul berish / so'rashish / boshqa narsa)", "",
              f"Tasdiqlangan kontaktlar: {ht['events']}, turi to'g'ri: {ht['correct']} "
              f"({_pct(ht['accuracy'])}).", "", "## Qo'l egasi (T4.1)", "",
              "| Tur | Hodisalar | To'g'ri | NOANIQ | Aniqlik |",
              "|---|---|---|---|---|"]  # fmt: skip
    for kind, r in res["owner"].items():
        lines.append(f"| {names[kind]} | {r['events']} | {r['correct']} | {r['ambiguous']} | "
                     f"{_pct(r['accuracy'])} |")  # fmt: skip
    lines += ["", "## Ssenariylar", "", "| Ssenariy | Yozuvlar | Kutilgan | Chiqqan hodisalar |",
              "|---|---|---|---|"]  # fmt: skip
    for sc, r in res["scenarios"].items():
        got = ", ".join(f"{names.get(k, k)}: {v}" for k, v in sorted(r["with"].items())) or "—"
        lines.append(f"| {sc} | {r['takes']} | {names.get(r['expected'] or '', "yo'q")} | {got} |")
    return "\n".join(lines) + "\n"
