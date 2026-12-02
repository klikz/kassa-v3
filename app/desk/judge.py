"""What a meeting of hands at a kassa was: money passed, or a handshake. Judged without a language model, from the
hands themselves as the cameras saw them (the perception records): how close they came, whether they clasped, right
hand to right hand, pumped up and down, how long. These are the old cash desk's measures (`cv/cash_hands.py`) so the
weights learnt on its 258 labelled meetings (`scripts/kassa_judge_train.py`) apply here. Pure.

A wrong "money" turns a greeting into a money moment, so the verdict says money only when the weights are sure, a
handshake only when they are sure of that, and `uncertain` otherwise (the page asks the user)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from app.desk.hands import WRISTS, hand_points

# The old desk's measures (cv/cash_hands.py): hands touch within this share of the two people's mean height, are
# held out to each other within REACH; pumping turns back by SHAKE_RATIO of the height.
CONTACT = 0.12
REACH = 0.2
SHAKE_RATIO = 0.02
# Hands apart longer than this (s) end the meeting being measured.
GAP_S = 1.0
# The records looked at: this long (s) around the candidate's own span.
PAD_S = 1.0
# A side ("left"/"right") counts only from a wrist the model is this sure of.
SIDE_SURE = 0.5
FEATURES = ("gap", "clasp", "right_right", "held", "shakes", "touch")
SIDES = ("cashier", "customer")
# How sure a guess is, said in words rather than as the weights' probability (which is no accuracy): `high` past its
# bound by this much, `mid` a verdict nearer its bound, `low` uncertain.
BAND_MARGIN = 0.1
BANDS = ("high", "mid", "low")


def _height(person: dict) -> float:
    x1, y1, x2, y2 = person["box"]
    return max(1.0, y2 - y1)


def _side_sure(person: dict, name: str) -> bool:
    points = person.get("kp") or []
    wrist = WRISTS[name]
    return wrist < len(points) and points[wrist][2] >= SIDE_SURE


def _closest(giver: dict, other: dict) -> tuple[float, str | None, str | None, float, float] | None:
    """The giver's and the other's nearest hands: their gap (share of the two people's mean height), which hands
    (None when unsure), and the middle point's height in the picture."""
    size = (_height(giver) + _height(other)) / 2
    best = None
    for mine, ax, ay in hand_points(giver):
        for theirs, bx, by in hand_points(other):
            gap = math.hypot(ax - bx, ay - by) / size
            if best is None or gap < best[0]:
                best = (
                    gap,
                    mine if _side_sure(giver, mine) else None,
                    theirs if _side_sure(other, theirs) else None,
                    (ay + by) / 2,
                    size,
                )
    return best


def _reversals(values: list[float], amplitude: float) -> int:
    """How many times the series turns back after moving at least `amplitude` (a handshake's pumping)."""
    if amplitude <= 0 or len(values) < 3:
        return 0
    turns, direction, extreme = 0, 0, values[0]
    for value in values[1:]:
        if direction >= 0 and value > extreme:
            extreme = value
            direction = 1 if direction == 0 and value - values[0] >= amplitude else direction
        elif direction <= 0 and value < extreme:
            extreme = value
            direction = -1 if direction == 0 and values[0] - value >= amplitude else direction
        if direction == 1 and extreme - value >= amplitude:
            turns, direction, extreme = turns + 1, -1, value
        elif direction == -1 and value - extreme >= amplitude:
            turns, direction, extreme = turns + 1, 1, value
    return turns


def side_features(
    frames: list[tuple[float, dict]], giver: int, taker: int | None = None
) -> dict | None:
    """One camera's measures of a meeting: `frames` are its `(tc, record)` around it, `giver` the track that gave
    (the cashier), `taker` the customer's (None: whoever's hand comes nearest the giver's). None when the two were
    never within REACH."""
    rows = []
    for tc, record in frames:
        people = {
            int(person["id"]): person
            for person in record.get("people") or []
            if person.get("id") is not None
        }
        mine = people.get(int(giver))
        if mine is None:
            continue
        others = (
            [people[taker]]
            if taker is not None and taker in people
            else [person for key, person in people.items() if key != int(giver)]
        )
        found = [item for item in (_closest(mine, other) for other in others) if item is not None]
        if found:
            rows.append((tc, min(found)))
    near = [(tc, item) for tc, item in rows if item[0] <= REACH]
    if not near:
        return None
    # The meeting is the run of near frames around the closest one, apart at most GAP_S.
    best = min(range(len(near)), key=lambda index: near[index][1][0])
    first = last = best
    while first > 0 and near[first][0] - near[first - 1][0] <= GAP_S:
        first -= 1
    while last < len(near) - 1 and near[last + 1][0] - near[last][0] <= GAP_S:
        last += 1
    run = near[first : last + 1]
    held = run[-1][0] - run[0][0]
    step = held / max(1, len(run) - 1)
    touches = sum(1 for _, item in run if item[0] <= CONTACT)
    sided = [(item[1], item[2]) for _, item in run if item[1] and item[2]]
    size = max(item[4] for _, item in run)
    return {
        "gap": round(min(item[0] for _, item in run), 3),
        "clasp": round(touches * step, 2),
        "right_right": round(sum(1 for pair in sided if pair == ("right", "right")) / len(sided), 2)
        if len(sided) >= 2
        else None,
        "held": round(held, 2),
        "shakes": _reversals([item[3] for _, item in run], SHAKE_RATIO * size),
        "touch": 1.0 if touches >= 2 else 0.0,
        "frames": len(run),
    }


def vector(features: dict) -> list[float]:
    """The measures in the weights' order; a missing one as the old desk's training rows had it (gap 1, else 0)."""
    values = []
    for name in FEATURES:
        value = features.get(name)
        values.append(float(1.0 if name == "gap" else 0.0) if value is None else float(value))
    return values


class Weights:
    """The learnt weights (`models/kassa/judge/vN/weights.json`): the measures' mean and spread, a weight each, a
    bias, and the two probability bounds the verdict needs."""

    def __init__(self, data: dict) -> None:
        self.mean = [float(item) for item in data["mean"]]
        self.std = [float(item) for item in data["std"]]
        self.weights = [float(item) for item in data["weights"]]
        self.bias = float(data["bias"])
        self.money_p = float(data["money_p"])
        self.handshake_p = float(data["handshake_p"])
        self.version = str(data.get("version") or "")

    @classmethod
    def load(cls, path: Path) -> Weights:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def money(self, features: dict) -> float:
        """How sure the weights are it was money (0..1)."""
        score = self.bias + sum(
            weight * (value - mean) / std
            for weight, value, mean, std in zip(self.weights, vector(features), self.mean, self.std)
        )
        return 1.0 / (1.0 + math.exp(-score))


def judge(features: dict[str, dict | None], weights: Weights) -> dict:
    """The verdict on one meeting from its sides' measures (`cashier` first: the weights were learnt on the cashier
    camera's view; the customer camera's stands in when the cashier's saw nothing)."""
    side = next((name for name in ("cashier", "customer") if features.get(name)), None)
    if side is None:
        return {"verdict": "uncertain", "p_money": None, "side": None, "band": "low"}
    p = weights.money(features[side])
    verdict = (
        "money"
        if p >= weights.money_p
        else "handshake"
        if p <= weights.handshake_p
        else "uncertain"
    )
    return {
        "verdict": verdict,
        "p_money": round(p, 3),
        "side": side,
        "band": confidence_band(verdict, p, weights),
    }


def confidence_band(verdict: str, p: float, weights: Weights) -> str:
    """`high` | `mid` | `low` (see BAND_MARGIN)."""
    if verdict == "money":
        return "high" if p >= weights.money_p + BAND_MARGIN else "mid"
    if verdict == "handshake":
        return "high" if p <= weights.handshake_p - BAND_MARGIN else "mid"
    return "low"


def meet_features(records: list[tuple[float, str, dict]], event: dict) -> dict[str, dict | None]:
    """Each camera side's measures of a `hands_meet` candidate (`start`, `end`, `features[side].giver`/`taker`),
    from the merged records `(tc, side, record)` of the session. A camera that did not find the meeting itself (it
    lost frames then, or saw the hands apart at its angle) is measured too, by the two people whose hands came
    closest there; its measures say so (`nearest`)."""
    found: dict[str, dict | None] = {}
    start, end = float(event["start"]), float(event.get("end") or event["start"])
    views = {
        side: view
        for side, view in (event.get("features") or {}).items()
        if side in SIDES and isinstance(view, dict)
    }
    for side in SIDES:
        frames = [
            (tc, record)
            for tc, name, record in records
            if name == side and start - PAD_S <= tc <= end + PAD_S
        ]
        view = views.get(side)
        if view is not None and view.get("giver") is not None:
            found[side] = side_features(frames, int(view["giver"]), view.get("taker"))
        elif views and frames:
            found[side] = _nearest(frames)
    return found


def _nearest(frames: list[tuple[float, dict]]) -> dict | None:
    """The measures of the two people whose hands came closest in `frames`."""
    tracks = sorted(
        {
            int(person["id"])
            for _, record in frames
            for person in record.get("people") or []
            if person.get("id") is not None
        }
    )
    measured = [
        item for item in (side_features(frames, track) for track in tracks) if item is not None
    ]
    if not measured:
        return None
    return {**min(measured, key=lambda item: item["gap"]), "nearest": True}


def active_weights(root: Path) -> Weights | None:
    """The weights `root/active.json` names (models/kassa/judge), or None when none is active or they can't be read."""
    try:
        version = json.loads((root / "active.json").read_text(encoding="utf-8"))["version"]
        return Weights.load(root / version / "weights.json")
    except (OSError, ValueError, KeyError):
        return None


def judge_candidates(
    candidates: list[dict], records: list[tuple[float, str, dict]], weights: Weights | None
) -> None:
    """Each `hands_meet` candidate's guess, kept in its features as `judge` ({verdict, p_money, side, version, and
    the measures}). A guess, not the event's verdict: that waits until the guesses meet the kassa's targets on the
    user's labels (`kassa_eval.py --verdicts`)."""
    for item in candidates:
        if item.get("kind") != "hands_meet":
            continue
        measured = meet_features(records, item)
        guess = judge(measured, weights) if weights is not None else {"verdict": None}
        item.setdefault("features", {})["judge"] = {
            **guess,
            "version": weights.version if weights is not None else None,
            "measures": {side: value for side, value in measured.items() if value},
        }


def verdict_scores(items: list[dict]) -> dict:
    """The guesses (`guess`) against the user's labels (`label`) of meetings of hands: the share of handshakes called
    money, and of money not called money (uncertain counts as missed: nobody is told)."""
    labelled = [
        item for item in items if item.get("label") in ("money", "handshake", "other", "nothing")
    ]
    guessed = [item for item in labelled if item.get("guess")]
    shakes = [item for item in guessed if item["label"] == "handshake"]
    money = [item for item in guessed if item["label"] == "money"]
    return {
        "labelled": len(labelled),
        "unguessed": len(labelled) - len(guessed),
        "handshakes": len(shakes),
        "money": len(money),
        "shake_as_money": sum(1 for item in shakes if item["guess"] == "money") / len(shakes)
        if shakes
        else 0.0,
        "money_missed": sum(1 for item in money if item["guess"] != "money") / len(money)
        if money
        else 0.0,
        "money_uncertain": sum(1 for item in money if item["guess"] == "uncertain"),
        "bands": band_scores(guessed),
    }


def band_scores(items: list[dict]) -> dict:
    """Per confidence band (`band`), how many labelled guesses there were and how many the label agreed with (an
    uncertain guess agrees with nothing)."""
    found = {band: {"n": 0, "right": 0} for band in BANDS}
    for item in items:
        band = item.get("band")
        if band not in found:
            continue
        found[band]["n"] += 1
        found[band]["right"] += int(item.get("guess") == item.get("label"))
    return found
