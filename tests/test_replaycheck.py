from app.logic.replaycheck import Expect, Got, match_case, summarize, to_markdown


def _g(kind, start, verdict="confirmed", typ=None, end=None):
    return Got(kind, typ or kind, start, end if end is not None else start + 1, verdict)


def test_match_found_false_and_missed():
    exp = [Expect("handshake", 12.0), Expect("desk_take", 40.0)]
    got = [
        _g("hand_contact", 11.0, typ="handshake"),
        _g("desk_cross", 20.0),
        _g("desk_cross", 25.0, verdict="rejected"),
    ]
    s1 = match_case(exp, got, stage2=False)
    s2 = match_case(exp, got, stage2=True)
    assert s2["hand"] == {
        "expected": 1,
        "found": 1,
        "false": 0,
        "dup": 0,
        "type_ok": 1,
        "swapped": 0,
    }
    assert s2["desk_cross"]["false"] == 1 and s1["desk_cross"]["false"] == 2
    assert s2["desk_take"]["found"] == 0
    assert [m["kind"] for m in s2["missed"]] == ["desk_take"]


def test_wrong_hand_type_and_swapped_direction_and_duplicates():
    exp = [Expect("handshake", 10.0), Expect("desk_put", 30.0)]
    got = [_g("hand_contact", 10.5), _g("desk_take", 31.0), _g("hand_contact", 12.0)]
    r = match_case(exp, got, stage2=True)
    assert r["hand"]["found"] == 1 and r["hand"]["type_ok"] == 0
    assert r["hand"]["dup"] == 1 and r["hand"]["false"] == 0
    assert r["desk_put"]["found"] == 0 and r["desk_put"]["swapped"] == 1
    assert r["desk_take"]["false"] == 0  # yo'nalish xatosi soxta deb ikki marta sanalmaydi


def test_expect_anywhere_and_out_of_tolerance():
    assert (
        match_case([Expect("desk_take", None)], [_g("desk_take", 99.0)], True)["desk_take"]["found"]
        == 1
    )
    r = match_case([Expect("desk_take", 10.0, tol=2.0)], [_g("desk_take", 15.0)], True)
    assert r["desk_take"]["found"] == 0 and r["desk_take"]["false"] == 1


def test_summary_and_markdown():
    cases = {
        "a": {
            "stage1": match_case([Expect("desk_take", 5.0)], [_g("desk_take", 5.0)], False),
            "stage2": match_case([Expect("desk_take", 5.0)], [_g("desk_take", 5.0)], True),
        }
    }
    tot = summarize(cases)
    assert tot["stage2"]["f1"] == 1.0
    md = to_markdown(cases, tot, previous={"stage2": {**tot["stage2"], "f1": 0.5}})
    assert "F1 1.00" in md and "+0.50" in md
