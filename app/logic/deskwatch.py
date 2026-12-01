"""Stol yuzasi kataklar bo'yicha (cv_grok `kassa/desk_watch.py` va `cv/scene_change.py` asosida).

Stol to'rtburchagi kesib olinadi va kataklarga bo'linadi. Har katak o'rganilgan fon bilan
yorqinligi bo'yicha emas, ichidagi **tuzilma** bo'yicha solishtiriladi (o'rtachasi ayirilgan
normallangan korrelyatsiya). Chiroq, avtomatik ekspozitsiya yoki IR rejimga o'tish yorqinlikni
o'zgartiradi, lekin qirralar joyida qoladi. Narsa esa o'z qirralarini olib keladi.

- Qo'l, bilak yoki tana ostidagi kataklar hech narsa demaydi (`covered`).
- Fon o'zgarmagan va ochiq kataklarda o'rganilib turadi. `ABSORB_S` tegilmay turgan narsa
  fonga qo'shiladi. Ochiq stolning katta qismi birdan o'zgarsa yorug'lik o'zgargan: fon qaytadan.
- `DeskCells` kataklar holatidan hodisa chiqaradi. Katak `settle_s` o'zgarib tursa:
  - tuzilma ko'paygan bo'lsa narsa qo'yilgan;
  - kamaygan bo'lsa stolda turgan narsa olingan (cv_grok buni ajratmasdi).
  Yo'nalish bahosi (`direction_score`, -1..1) ikki o'lchovdan: katak ichidagi yoyilish va
  qirralar kuchi (Sobel), ikkalasi ham fonga nisbatan normallangan. |baho| < `DIR_MIN` bo'lsa
  yo'nalish noaniq deb belgilanadi: ikkinchi kamera yoki 2-bosqich (to'liq o'lchamdagi oldin /
  keyin kesimlari) hal qiladi.
  O'zgargan katak fonga qaytsa: qo'yilgan narsa olingan, olingan narsa qaytarilgan.
  Kim qilgani: o'zgarishdan oldingi `HAND_BEFORE_S` ichida katak ustidagi oxirgi qo'l.
  Kassir qo'ygan narsani mijoz olsa `passed_from = "cashier"`.
- Kirgan odam ramkasi (`blockers`) ostidagi kataklar u ketmaguncha hal qilinmaydi: stol yonidan
  o'tayotgan odamning boshi yoki yelkasi kataklarni to'sadi, bu narsa emas. Narsa haqiqatan
  qo'yilgan yoki olingan bo'lsa odam ketgach ham o'zgarish turadi va hodisa o'sha vaqt bilan
  yoziladi.

Koordinatalar kadrga nisbiy (0..1). Model kerak emas.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from app.logic.sessions import point_in_poly

CELL = 10  # katak tomoni (kesilgan rasm pikselida)
TEXTURE = 4.0  # shundan kam yoyilgan katakda tuzilma yo'q
NCC_CHANGED = 0.5
SPREAD_RATIO = 2.5
CLIPPED_SHARE = 0.3
LEARN_RATE = 0.1
RESET_SHARE = 0.3
RESET_MIN_CELLS = 20
ABSORB_S = 300.0
POINT_SCORE = 0.3
HAND_BEFORE_S = 3.0
TORSO = (5, 6, 12, 11)
UPPER = (0, 1, 2, 3, 4, 5, 6)
ARMS = ((7, 9), (8, 10))  # tirsak -> bilak
HAND_REACH = 0.35  # kaft bilakdan bilak uzunligining shu qismicha oldinda
BLOCK_PAD = 0.01  # ramkani shuncha kengaytirish (kadr ulushi)
BLOCK_GROW = 0.2  # va o'lchamining shuncha qismi (yurganda xiralik, qo'llar ramkadan chiqadi)
HAND_KEEP_S = 60.0
DIR_MIN = 0.1  # shundan kichik yo'nalish bahosi - noaniq


def direction_score(cur: np.ndarray, bg: np.ndarray) -> float:
    """Narsa paydo bo'ldimi (+) yoki ketdimi (-): ikki kulrang kesim (bir xil o'lcham).
    Yoyilish va qirralar kuchining normallangan farqlari o'rtachasi, -1..1."""
    cur, bg = np.asarray(cur, np.float32), np.asarray(bg, np.float32)

    def grad(x: np.ndarray) -> float:
        gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.sqrt(gx * gx + gy * gy).mean())

    sa, sb = float(cur.std()), float(bg.std())
    ga, gb = grad(cur), grad(bg)
    return 0.5 * (sa - sb) / (sa + sb + 1e-6) + 0.5 * (ga - gb) / (ga + gb + 1e-6)


def _cells(image: np.ndarray) -> np.ndarray:
    rows, cols = image.shape[0] // CELL, image.shape[1] // CELL
    return image.reshape(rows, CELL, cols, CELL).transpose(0, 2, 1, 3).reshape(rows, cols, -1)


def structure(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Har katak piksellari o'rtachasiz va ularning yoyilishi (yorqinlik olib tashlangan)."""
    c = _cells(image)
    centred = c - c.mean(axis=2, keepdims=True)
    return centred, centred.std(axis=2)


def changed_cells(cur: np.ndarray, bg: np.ndarray, clipped: np.ndarray | None = None
                  ) -> np.ndarray:  # fmt: skip
    """Tuzilmasi fondan farq qiladigan kataklar. Oqarib yoki qorayib ketgan kataklar olinmaydi."""
    a, sa = structure(cur)
    b, sb = structure(bg)
    ncc = (a * b).mean(axis=-1) / np.maximum(sa * sb, 1e-6)
    textured = np.minimum(sa, sb) >= TEXTURE
    appeared = np.maximum(sa, sb) >= TEXTURE * 2
    ratio = np.maximum(sa, sb) / np.maximum(np.minimum(sa, sb), 1.0)
    out = (textured & (ncc < NCC_CHANGED)) | (appeared & (ratio > SPREAD_RATIO))
    if clipped is not None:
        out &= _cells(clipped).mean(axis=2) <= CLIPPED_SHARE
    return out


def hand_tips(kps: np.ndarray, thr: float = POINT_SCORE) -> list[np.ndarray]:
    """Kaft joylari: bilakdan tirsak yo'nalishining teskarisiga biroz oldinda (bizda qo'l
    nuqtalari yo'q, faqat 17 tana nuqtasi)."""
    out = []
    for el, wr in ARMS:
        if kps[wr, 2] < thr:
            continue
        w = kps[wr, :2]
        out.append(w + HAND_REACH * (w - kps[el, :2]) if kps[el, 2] >= thr else w)
    return out


class DeskWatch:
    """Bitta kameradagi stol kataklari: o'zgargan va yopilgan kataklar."""

    def __init__(self, desk: np.ndarray, rows: int = 18, cols: int = 32) -> None:
        desk = np.asarray(desk, float)
        self.box = np.array([*desk.min(axis=0), *desk.max(axis=0)])  # x1, y1, x2, y2 (ulush)
        self.rows, self.cols = rows, cols
        self.cw = max(1e-6, (self.box[2] - self.box[0]) / cols)
        self.ch = max(1e-6, (self.box[3] - self.box[1]) / rows)
        self.inside = np.array([
            [point_in_poly(self.center(r, c), desk) for c in range(cols)] for r in range(rows)
        ])  # fmt: skip
        self.background: np.ndarray | None = None
        self.grey: np.ndarray | None = None
        self.changed_since = np.full((rows, cols), np.nan)

    def center(self, r: int, c: int) -> np.ndarray:
        return np.array([self.box[0] + (c + 0.5) * self.cw, self.box[1] + (r + 0.5) * self.ch])

    def cell(self, p: np.ndarray) -> tuple[float, float]:
        """Nuqta (ulush) -> (ustun, qator) katak birligida."""
        return (p[0] - self.box[0]) / self.cw, (p[1] - self.box[1]) / self.ch

    def under_boxes(self, boxes: list[np.ndarray]) -> set[tuple[int, int]]:
        """Ramkalar (x1, y1, x2, y2 kadrga nisbiy) ostidagi kataklar."""
        out: set[tuple[int, int]] = set()
        for b in boxes:
            px = BLOCK_PAD + BLOCK_GROW * (b[2] - b[0])
            py = BLOCK_PAD + BLOCK_GROW * (b[3] - b[1])
            c1, r1 = self.cell(np.array([b[0] - px, b[1] - py]))
            c2, r2 = self.cell(np.array([b[2] + px, b[3] + py]))
            rs = range(max(0, int(np.floor(r1))), min(self.rows, int(np.ceil(r2))))
            cs = range(max(0, int(np.floor(c1))), min(self.cols, int(np.ceil(c2))))
            out.update((r, c) for r in rs for c in cs)
        return out

    def cells_near(self, p: np.ndarray) -> list[tuple[int, int]]:
        x, y = self.cell(p)
        c0, r0 = int(np.floor(x)), int(np.floor(y))
        return [(r, c) for r in range(r0 - 1, r0 + 2) for c in range(c0 - 1, c0 + 2)
                if 0 <= r < self.rows and 0 <= c < self.cols]  # fmt: skip

    def _grey(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame.shape[:2]
        x1, y1 = int(self.box[0] * w), int(self.box[1] * h)
        x2, y2 = max(x1 + 1, int(self.box[2] * w)), max(y1 + 1, int(self.box[3] * h))
        small = cv2.resize(frame[y1:y2, x1:x2], (self.cols * CELL, self.rows * CELL),
                           interpolation=cv2.INTER_AREA)  # fmt: skip
        if small.ndim == 3:
            mx = small.max(axis=2)
            small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            mx = small
        clipped = ((mx >= 250) | (mx <= 8)).astype(np.float32)
        return cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32), clipped

    def covered(self, people: list[np.ndarray]) -> np.ndarray:
        """Bilak, kaft yoki tana ostidagi kataklar. `people`: nuqtalar (17,3) kadrga nisbiy."""
        mask = np.zeros((self.rows, self.cols), np.uint8)

        def pt(k: np.ndarray, i: int) -> tuple[int, int] | None:
            if k[i, 2] < POINT_SCORE:
                return None
            x, y = self.cell(k[i, :2])
            return round(x), round(y)

        for k in people:
            torso = [pt(k, i) for i in TORSO]
            if all(p is not None for p in torso):
                cv2.fillPoly(mask, [np.array(torso, np.int32)], 1)
            upper = [p for p in (pt(k, i) for i in UPPER) if p is not None]
            if pt(k, 5) is not None and pt(k, 6) is not None and len(upper) >= 3:
                body = np.zeros_like(mask)
                cv2.fillPoly(body, [cv2.convexHull(np.array(upper, np.int32))], 1)
                mask |= cv2.dilate(body, np.ones((5, 5), np.uint8))
            for el, wr in ARMS:
                a, b = pt(k, el), pt(k, wr)
                if a is not None and b is not None:
                    cv2.line(mask, a, b, 1, 3)
            for tip in hand_tips(k):
                x, y = self.cell(tip)
                cv2.circle(mask, (round(x), round(y)), 2, 1, -1)
        return mask.astype(bool)

    def update(self, ts: float, frame: np.ndarray, people: list[np.ndarray]
               ) -> tuple[np.ndarray, np.ndarray, bool]:  # fmt: skip
        """(o'zgargan, yopilgan, fon qaytadan o'rganildimi)."""
        grey, clipped = self._grey(frame)
        self.grey = grey
        covered = self.covered(people) & self.inside
        if self.background is None or self.background.shape != grey.shape:
            self.background = grey.copy()
        changed = changed_cells(grey, self.background, clipped) & self.inside & ~covered
        open_cells = int((self.inside & ~covered).sum())
        reset = int(changed.sum()) >= max(RESET_MIN_CELLS, RESET_SHARE * open_cells)
        px = np.ones((CELL, CELL), bool)
        if reset:  # yorug'lik o'zgardi: stol qaytadan o'rganiladi
            self.background = np.where(np.kron(covered, px), self.background, grey)
            self.changed_since[:] = np.nan
            changed = np.zeros_like(changed)
        quiet = ~changed & ~covered
        self.changed_since = np.where(
            changed, np.where(np.isnan(self.changed_since), ts, self.changed_since), np.nan
        )
        absorb = changed & (ts - np.nan_to_num(self.changed_since, nan=ts) >= ABSORB_S)
        bg = self.background
        bg = np.where(np.kron(quiet, px), bg * (1 - LEARN_RATE) + grey * LEARN_RATE, bg)
        self.background = np.where(np.kron(absorb, px), grey, bg)
        self.changed_since[absorb] = np.nan
        return changed, covered, reset

    def direction(self, cells: list[tuple[int, int]]) -> float:
        """Kataklar guruhi uchun `direction_score` (hozirgi kadr va fon, guruh to'rtburchagi
        ichida, faqat guruh kataklari)."""
        if self.grey is None or self.background is None or not cells:
            return 0.0
        rs, cs = [r for r, _ in cells], [c for _, c in cells]
        r1, r2, c1, c2 = min(rs), max(rs) + 1, min(cs), max(cs) + 1
        sl = (slice(r1 * CELL, r2 * CELL), slice(c1 * CELL, c2 * CELL))
        mask = np.zeros((r2 - r1, c2 - c1), bool)
        for r, c in cells:
            mask[r - r1, c - c1] = True
        m = np.kron(mask, np.ones((CELL, CELL), bool))
        cur, bg = self.grey[sl], self.background[sl]
        # guruhdan tashqari piksellar ikkalasida bir xil: farqqa ta'sir qilmaydi
        return direction_score(np.where(m, cur, bg), bg)


def patches(cells: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Kataklarni bog'langan guruhlarga ajratish (8 qo'shni)."""
    left, out = set(cells), []
    while left:
        stack, patch = [left.pop()], []
        while stack:
            r, c = stack.pop()
            patch.append((r, c))
            for n in [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]:
                if n in left:
                    left.remove(n)
                    stack.append(n)
        out.append(sorted(patch))
    return out


@dataclass
class _Cell:
    since: float
    texture: float = 0.0
    state: str = "new"  # new | put | taken | nobody
    gone: float | None = None
    track: int | None = None
    role: str | None = None
    group: int = 0
    at: float = 0.0


@dataclass
class Change:
    kind: str  # desk_put | desk_take
    start: float
    end: float
    track: int
    role: str | None
    cells: list[tuple[int, int]]
    passed_from: str | None = None
    direction: float | None = None  # `direction_score`; None: fonga qaytish bo'yicha aniq


@dataclass
class DeskCells:
    """Kataklar holatidan stolga qo'yish va stoldan olish hodisalari."""

    watch: DeskWatch
    settle_s: float = 1.0
    min_cells: int = 2
    hands: dict[tuple[int, int], list[tuple[float, int]]] = field(default_factory=dict)
    cells: dict[tuple[int, int], _Cell] = field(default_factory=dict)
    next_group: int = 0

    def see_hands(self, ts: float, tips: list[tuple[int, np.ndarray]]) -> None:
        """`tips`: (trek, bilak yoki kaft joyi) - hozir ko'rinayotgan qo'llar."""
        for tid, p in tips:
            for cell in self.watch.cells_near(p):
                h = self.hands.setdefault(cell, [])
                if not h or h[-1] != (ts, tid):
                    h.append((ts, tid))
        # odam stol ustida turib qolsa hodisa u ketgach hal qilinadi: qo'llar uzoqroq eslanadi
        keep = self.settle_s + HAND_BEFORE_S + HAND_KEEP_S
        for cell in list(self.hands):
            self.hands[cell] = [x for x in self.hands[cell] if x[0] >= ts - keep]
            if not self.hands[cell]:
                del self.hands[cell]

    def _who(self, cells, before: float) -> int | None:
        best = None
        for cell in cells:
            for at, tid in self.hands.get(cell, []):
                if before - HAND_BEFORE_S <= at <= before and (best is None or at > best[0]):
                    best = (at, tid)
        return None if best is None else best[1]

    def step(self, ts: float, frame: np.ndarray, people: list[np.ndarray],
             roles: dict[int, str | None], blockers: list[np.ndarray] | None = None
             ) -> list[Change]:  # fmt: skip
        changed, covered, reset = self.watch.update(ts, frame, people)
        if reset:
            self.cells = {}
            return []
        ch = {tuple(x) for x in np.argwhere(changed)}
        cov = {tuple(x) for x in np.argwhere(covered)}
        # odam ramkasi ostidagi kataklar: kuzatiladi, lekin u ketmaguncha hal qilinmaydi
        hold = self.watch.under_boxes(blockers or [])
        for cell in ch:
            info = self.cells.setdefault(cell, _Cell(ts))
            info.gone = None
        for cell, info in self.cells.items():
            if cell not in ch and cell not in cov and info.gone is None:
                info.gone = ts
        out: list[Change] = []
        # yangi o'zgarishlar turg'unlashdi: qo'yildi yoki (stolda turgani) olindi
        settled = [c for c, i in self.cells.items()
                   if i.state == "new" and i.gone is None and c not in cov and c not in hold
                   and ts - i.since >= self.settle_s]  # fmt: skip
        by: dict[tuple[int, str], list[tuple[int, int]]] = {}
        score: dict[tuple[int, str], list[tuple[float, int]]] = {}
        for patch in patches(settled):  # bitta narsa - bog'langan kataklar, egasi bitta
            tid = self._who(patch, min(self.cells[c].since for c in patch))
            if tid is None:
                for c in patch:
                    self.cells[c].state = "nobody"
                continue
            d = self.watch.direction(patch)
            kind = "put" if d >= 0 else "taken"
            by.setdefault((tid, kind), []).extend(patch)
            score.setdefault((tid, kind), []).append((d, len(patch)))
        for (tid, kind), group in by.items():
            if len(group) < self.min_cells:
                for c in group:
                    self.cells[c].state = "nobody"
                continue
            self.next_group += 1
            start = min(self.cells[c].since for c in group)
            for c in group:
                info = self.cells[c]
                info.state, info.track, info.role = kind, tid, roles.get(tid)
                info.group, info.at = self.next_group, start
            ev = "desk_put" if kind == "put" else "desk_take"
            parts = score[(tid, kind)]
            d = sum(s * n for s, n in parts) / max(sum(n for _s, n in parts), 1)
            out.append(Change(ev, start, ts, tid, roles.get(tid), sorted(group),
                              direction=round(float(d), 3)))  # fmt: skip
        # o'zgargan joy fonga qaytdi: qo'yilgani olindi yoki olingani qaytarildi
        gone = [c for c, i in self.cells.items()
                if i.gone is not None and ts - i.gone >= self.settle_s
                and (i.state == "new" or c not in hold)]  # fmt: skip
        back: dict[tuple, list[tuple[int, int]]] = {}
        done = [(c, self.cells.pop(c)) for c in gone]
        done = {c: i for c, i in done if i.state in ("put", "taken")}
        for patch in patches(list(done)):
            tid = self._who(patch, max(done[c].gone or ts for c in patch))
            if tid is None:
                continue
            for c in patch:
                i = done[c]
                back.setdefault((tid, i.state, i.group, i.role), []).append(c)
        for (tid, state, _g, first_role), group in back.items():
            if len(group) < self.min_cells:
                continue
            role = roles.get(tid)
            if state == "put":
                passed = first_role if first_role and first_role != role else None
                out.append(Change("desk_take", ts - self.settle_s, ts, tid, role, sorted(group),
                                  passed))  # fmt: skip
            else:
                out.append(Change("desk_put", ts - self.settle_s, ts, tid, role, sorted(group)))
        return out

    def where(self, cells: list[tuple[int, int]]) -> tuple[list[float], list[float]]:
        """(markaz, to'rtburchak x1 y1 x2 y2) kadr ulushida."""
        w = self.watch
        rs, cs = [r for r, _ in cells], [c for _, c in cells]
        box = [w.box[0] + min(cs) * w.cw, w.box[1] + min(rs) * w.ch,
               w.box[0] + (max(cs) + 1) * w.cw, w.box[1] + (max(rs) + 1) * w.ch]  # fmt: skip
        center = np.mean([w.center(r, c) for r, c in cells], axis=0)
        return [round(float(x), 3) for x in center], [round(float(x), 4) for x in box]
