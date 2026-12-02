"""Qayta o'ynatish tekshiruvi: kutilgan va topilgan stol hodisalarini solishtirish.

`tools/replay_check.py` saqlangan oynalarni (sessiya, admin baholagan vaqt oralig'i yoki
sahnalashtirilgan yozuv) `vision --dry-run` bilan qayta o'ynatadi. Har hodisa (`--events-out`
JSONL) shu yerda kutilganlar bilan solishtiriladi. Natijada har o'zgarishdan keyin to'g'ri,
soxta va o'tkazib yuborilgan hodisalar soni chiqadi.

Hodisa oilalari:
- qo'l (`hand_contact` va uning aniq turlari `handshake`, `money_transfer`, `item_transfer`);
- `desk_take`, `desk_put`, `desk_cross`.

Kutilgan hodisa `{"kind", "at", "tol"}`: `at` video boshidan soniya, `None` bo'lsa butun
klip ichida istalgan joyda. Topilgan hodisa oilasi va vaqti mos kelsa (`|start - at| <= tol`)
to'g'ri hisoblanadi. Aniq tur farq qilsa (masalan kutilgan `handshake`, topilgan oddiy
`hand_contact`), bu alohida "tur xato" deb sanaladi. Olish va qo'yish bir-biriga
almashsa, bu "yo'nalish xato" deb sanaladi.
1-bosqich: barcha hodisalar; 2-bosqich: rad etilmaganlari (Telegramga boradiganlar).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

HAND = ("hand_contact", "handshake", "money_transfer", "item_transfer")
FAMILIES = ("hand", "desk_take", "desk_put", "desk_cross")
DEFAULT_TOL = 4.0
NAMES = {"hand": "Qo'l kontakti", "desk_take": "Stoldan olish", "desk_put": "Stolga qo'yish",
         "desk_cross": "Kassir tomoniga o'tish"}  # fmt: skip


def family(kind: str) -> str:
    return "hand" if kind in HAND else kind


@dataclass
class Expect:
    kind: str
    at: float | None = None
    tol: float = DEFAULT_TOL
    note: str = ""

    @property
    def family(self) -> str:
        return family(self.kind)


@dataclass
class Got:
    kind: str  # 1-bosqich turi
    type: str  # 2-bosqichdan keyingi tur
    start: float
    end: float
    verdict: str
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def family(self) -> str:
        return family(self.kind)

    @property
    def passed(self) -> bool:
        return self.verdict != "rejected"

    @classmethod
    def from_record(cls, r: dict[str, Any]) -> Got:
        return cls(r["kind"], r.get("type") or r["kind"], float(r["start"]), float(r["end"]),
                   r.get("verdict", "unknown"), r)  # fmt: skip


def _near(e: Expect, g: Got) -> float | None:
    """Vaqt farqi (mos kelsa) yoki None."""
    if e.at is None:
        return 0.0
    # hodisa oralig'i kutilgan nuqtani qamrasa ham mos
    if g.start - e.tol <= e.at <= g.end + e.tol:
        return 0.0 if g.start <= e.at <= g.end else min(abs(g.start - e.at), abs(g.end - e.at))
    return None


def match_case(expect: list[Expect], got: list[Got], stage2: bool) -> dict[str, Any]:
    """Bitta oyna: har oila bo'yicha topilgan / soxta / o'tkazilgan va takrorlar."""
    evs = [g for g in got if g.passed or not stage2]
    used: set[int] = set()
    matched: dict[int, int] = {}  # kutilgan -> topilgan
    pairs = sorted(
        ((d, i, j) for i, e in enumerate(expect) for j, g in enumerate(evs)
         if g.family == e.family and (d := _near(e, g)) is not None),
        key=lambda x: x[0],
    )  # fmt: skip
    for _d, i, j in pairs:
        if i in matched or j in used:
            continue
        matched[i] = j
        used.add(j)
    # yo'nalish xatosi: kutilgan olish/qo'yish o'rnida teskarisi
    swapped: dict[int, int] = {}
    for i, e in enumerate(expect):
        if i in matched or e.family not in ("desk_take", "desk_put"):
            continue
        other = "desk_put" if e.family == "desk_take" else "desk_take"
        for j, g in enumerate(evs):
            if j not in used and g.family == other and _near(e, g) is not None:
                swapped[i] = j
                used.add(j)
                break
    # takror: bitta kutilgan hodisa uchun bir necha hodisa (soxta emas, lekin ortiqcha xabar)
    dup: set[int] = set()
    for j, g in enumerate(evs):
        if j in used:
            continue
        if any(e.family == g.family and _near(e, g) is not None for e in expect):
            dup.add(j)
    out: dict[str, Any] = {}
    for fam in FAMILIES:
        exp_i = [i for i, e in enumerate(expect) if e.family == fam]
        got_j = [j for j, g in enumerate(evs) if g.family == fam]
        found = [i for i in exp_i if i in matched]
        typed = [i for i in found
                 if expect[i].kind in ("hand_contact", evs[matched[i]].type)]  # fmt: skip
        out[fam] = {
            "expected": len(exp_i),
            "found": len(found),
            "false": sum(1 for j in got_j if j not in used and j not in dup),
            "dup": sum(1 for j in got_j if j in dup),
            "type_ok": len(typed),
            "swapped": sum(1 for i in exp_i if i in swapped),
        }
    out["missed"] = [expect[i].__dict__ for i in range(len(expect))
                     if i not in matched]  # fmt: skip
    out["false_events"] = [
        {"type": evs[j].type, "start": evs[j].start, "verdict": evs[j].verdict}
        for j in range(len(evs)) if j not in used and j not in dup
    ]  # fmt: skip
    return out


def summarize(per_case: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Barcha oynalar yig'indisi: oila bo'yicha va umumiy (2-bosqich F1)."""
    tot: dict[str, Any] = {}
    for st in ("stage1", "stage2"):
        fams = {}
        for fam in FAMILIES:
            keys = ("expected", "found", "false", "dup", "type_ok", "swapped")
            row = {k: sum(c[st][fam][k] for c in per_case.values()) for k in keys}
            row["recall"] = _ratio(row["found"], row["expected"])
            row["precision"] = _ratio(row["found"], row["found"] + row["false"])
            fams[fam] = row
        e = sum(r["expected"] for r in fams.values())
        f = sum(r["found"] for r in fams.values())
        fp = sum(r["false"] for r in fams.values())
        p, r = _ratio(f, f + fp), _ratio(f, e)
        f1 = round(2 * p * r / (p + r), 3) if p and r else 0.0
        tot[st] = {"families": fams, "expected": e, "found": f, "false": fp,
                   "precision": p, "recall": r, "f1": f1}  # fmt: skip
    return tot


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 3) if b else None


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{v * 100:.0f}%"


def to_markdown(per_case: dict[str, dict[str, Any]], total: dict[str, Any],
                previous: dict[str, Any] | None = None) -> str:  # fmt: skip
    lines = ["## Oynalar (2-bosqich)", "",
             "| Oyna | Kutilgan | Topildi | Soxta | Takror | O'tkazilgan | Soxtalar |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, c in per_case.items():
        s2 = c["stage2"]
        e = sum(s2[f]["expected"] for f in FAMILIES)
        f = sum(s2[f]["found"] for f in FAMILIES)
        fp = sum(s2[f]["false"] for f in FAMILIES)
        dp = sum(s2[f]["dup"] for f in FAMILIES)
        missed = ", ".join(f"{m['kind']}@{m['at']}" for m in s2["missed"]) or "—"
        falses = ", ".join(f"{x['type']}@{x['start']:.0f}" for x in s2["false_events"]) or "—"
        lines.append(f"| {name} | {e} | {f} | {fp} | {dp} | {missed} | {falses} |")
    lines += ["", "## Jami (1-bosqich / 2-bosqich)", "",
              "| Tur | Kutilgan | Topildi | Soxta | Takror | Tur to'g'ri | Yo'nalish xato "
              "| Recall | Precision |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for fam in FAMILIES:
        a, b = total["stage1"]["families"][fam], total["stage2"]["families"][fam]
        lines.append(
            f"| {NAMES[fam]} | {a['expected']} | {a['found']} / {b['found']} | "
            f"{a['false']} / {b['false']} | {a['dup']} / {b['dup']} | {b['type_ok']} | "
            f"{b['swapped']} | {_pct(a['recall'])} / {_pct(b['recall'])} | "
            f"{_pct(a['precision'])} / {_pct(b['precision'])} |"
        )
    s2 = total["stage2"]
    lines += ["", f"**2-bosqich:** topildi {s2['found']}/{s2['expected']}, soxta {s2['false']}, "
              f"precision {_pct(s2['precision'])}, recall {_pct(s2['recall'])}, "
              f"F1 {s2['f1']:.2f}"]  # fmt: skip
    if previous:
        p2 = previous["stage2"]
        lines.append(
            f"Oldingi o'lchov: topildi {p2['found']}/{p2['expected']}, soxta "
            f"{p2['false']}, F1 {p2['f1']:.2f} (farq {s2['f1'] - p2['f1']:+.2f})"
        )
    return "\n".join(lines) + "\n"
