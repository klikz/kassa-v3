"""O'qitish to'plamlari bo'linishi: barqaror va qotirilgan."""

from app.logic.splits import assign


def test_split_stable_and_frozen():
    split: dict[str, str] = {}
    got = {g: assign(g, split) for g in (f"staged-{i}" for i in range(400))}
    counts = {k: list(got.values()).count(k) for k in ("train", "val", "test")}
    assert 240 <= counts["train"] <= 320 and 30 <= counts["test"] <= 90
    again: dict[str, str] = {}
    assert all(assign(g, again) == s for g, s in got.items())  # barqaror (xesh)
    frozen = {"staged-1": "test"}
    assert assign("staged-1", frozen) == "test"  # avval berilgani o'zgarmaydi
