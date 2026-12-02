"""Perception log: one camera side's per-frame people and keypoints in minute files."""

import gzip
import json
from datetime import UTC, datetime

import numpy as np

from app.desk.plog import PlogWriter, frame_record, read_range

T0 = datetime(2026, 10, 22, 10, 0, 0, tzinfo=UTC).timestamp()


def person(track: int = 1) -> dict:
    return {"id": track, "box": (10.4, 20.6, 110.2, 300.9), "conf": 0.876, "kp": np.full((65, 3), [12.6, 40.2, 0.912])}


def test_frame_record_rounds():
    record = frame_record(T0 + 0.12345, None, 7, (3840, 2160), [person()])
    assert record["t"] == round(T0 + 0.12345, 3) and record["tc"] is None and record["seq"] == 7
    assert record["wh"] == [3840, 2160]
    one = record["people"][0]
    assert one["id"] == 1 and one["box"] == [10, 21, 110, 301] and one["conf"] == 0.88
    assert len(one["kp"]) == 65 and one["kp"][0] == [13, 40, 0.91]
    json.dumps(record)


def test_records_round_trip_across_minutes(tmp_path):
    writer = PlogWriter(tmp_path)
    times = [T0 + second for second in range(0, 180, 2)]
    for t in times:
        writer.write(frame_record(t, t - 0.7, 0, (10, 10), [person()]))
    names = sorted(path.name for path in tmp_path.iterdir())
    assert names == ["20261022-1000.jsonl.gz", "20261022-1001.jsonl.gz", "20261022-1002.jsonl"]
    got = list(read_range(tmp_path, T0, T0 + 200))
    assert [record["t"] for record in got] == [round(t, 3) for t in times]
    assert [record["t"] for record in read_range(tmp_path, T0 + 59, T0 + 61)] == [round(T0 + 60, 3)]
    writer.close()
    assert sorted(path.name for path in tmp_path.iterdir())[-1] == "20261022-1002.jsonl.gz"


def test_truncated_last_line_is_skipped(tmp_path):
    writer = PlogWriter(tmp_path)
    for t in (T0, T0 + 1):
        writer.write(frame_record(t, None, 0, (10, 10), [person()]))
    with (tmp_path / "20261022-1000.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"t": 12')
    assert len(list(read_range(tmp_path, T0 - 1, T0 + 10))) == 2


def test_truncated_gzip_is_read_as_far_as_it_goes(tmp_path):
    whole = (json.dumps(frame_record(T0, None, 0, (10, 10), [])) + "\n").encode() * 50
    packed = gzip.compress(whole)
    (tmp_path / "20261022-1000.jsonl.gz").write_bytes(packed[: len(packed) // 2])
    got = list(read_range(tmp_path, T0 - 1, T0 + 1))
    assert len(got) < 50


def test_idle_records_are_thinned(tmp_path):
    writer = PlogWriter(tmp_path)
    for index in range(30):
        writer.write(frame_record(T0 + index * 0.1, None, index, (10, 10), []))
    writer.write(frame_record(T0 + 3.05, None, 31, (10, 10), [person()]))
    got = list(read_range(tmp_path, T0 - 1, T0 + 10))
    assert len(got) == 4 and got[-1]["people"]


def test_old_files_pruned(tmp_path):
    (tmp_path / "20261007-0900.jsonl.gz").write_bytes(b"")
    (tmp_path / "20261021-0900.jsonl.gz").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("kept")
    writer = PlogWriter(tmp_path, keep_days=14)
    writer.write(frame_record(T0, None, 0, (10, 10), [person()]))
    names = {path.name for path in tmp_path.iterdir()}
    assert "20261007-0900.jsonl.gz" not in names
    assert {"20261021-0900.jsonl.gz", "notes.txt"} <= names


def test_reader_of_missing_folder_is_empty(tmp_path):
    assert list(read_range(tmp_path / "none", T0, T0 + 1)) == []


def test_a_writer_made_again_within_a_minute_keeps_what_was_written(tmp_path):
    first = PlogWriter(tmp_path)
    for index in range(20):
        first.write(frame_record(T0 + index * 0.1, None, index, (10, 10), [person()]))
    first.close()                                       # a zone was saved: the thread makes a new writer
    second = PlogWriter(tmp_path)
    for index in range(20, 40):
        second.write(frame_record(T0 + index * 0.1, None, index, (10, 10), [person()]))
    second.write(frame_record(T0 + 61, None, 99, (10, 10), [person()]))
    second.close()
    seqs = [record["seq"] for record in read_range(tmp_path, T0 - 1, T0 + 59)]
    assert seqs == list(range(40))


from app.desk.plog import PlogTail, SideMerger  # noqa: E402


def test_tail_reads_only_new_lines(tmp_path):
    writer = PlogWriter(tmp_path)
    tail = PlogTail(tmp_path, since=T0 - 1)
    writer.write(frame_record(T0, T0, 1, (10, 10), [person()]))
    assert [record["seq"] for record in tail.read()] == [1]
    assert tail.read() == []
    writer.write(frame_record(T0 + 1, T0 + 1, 2, (10, 10), [person()]))
    assert [record["seq"] for record in tail.read()] == [2]


def test_tail_keeps_a_partial_line_for_later(tmp_path):
    tail = PlogTail(tmp_path, since=T0 - 1)
    path = tmp_path / "20261022-1000.jsonl"
    whole = json.dumps(frame_record(T0, T0, 1, (10, 10), []))
    path.write_text(whole[:20], encoding="utf-8")
    assert tail.read() == []
    path.write_text(whole + "\n", encoding="utf-8")
    assert [record["seq"] for record in tail.read()] == [1]


def test_tail_follows_a_minute_that_was_packed(tmp_path):
    writer = PlogWriter(tmp_path)
    tail = PlogTail(tmp_path, since=T0 - 1)
    writer.write(frame_record(T0, T0, 1, (10, 10), [person()]))
    assert [record["seq"] for record in tail.read()] == [1]
    writer.write(frame_record(T0 + 30, T0 + 30, 2, (10, 10), [person()]))
    writer.write(frame_record(T0 + 61, T0 + 61, 3, (10, 10), [person()]))   # the minute is gzipped now
    assert [record["seq"] for record in tail.read()] == [2, 3]
    assert tail.read() == []


def test_tail_from_since_skips_older_records(tmp_path):
    writer = PlogWriter(tmp_path)
    for index in range(5):
        writer.write(frame_record(T0 + index, T0 + index, index, (10, 10), [person()]))
    assert [record["seq"] for record in PlogTail(tmp_path, since=T0 + 2.5).read()] == [3, 4]


def test_merge_orders_by_capture_time_and_waits_for_the_slower_side():
    merger = SideMerger(lag_s=1.0)
    merger.push("cashier", [{"tc": 10.0, "seq": 1}, {"tc": 12.0, "seq": 2}, {"tc": None, "seq": 9}])
    merger.push("customer", [{"tc": 10.5, "seq": 3}])
    assert merger.ready() == []                          # the customer side may still bring frames before 10.5
    merger.push("customer", [{"tc": 13.5, "seq": 4}])
    assert [(tc, side) for tc, side, _ in merger.ready()] == [(10.0, "cashier"), (10.5, "customer")]
    merger.push("cashier", [{"tc": 15.0, "seq": 5}])
    assert [(tc, side) for tc, side, _ in merger.ready()] == [(12.0, "cashier")]


def test_merge_does_not_wait_for_a_side_that_stopped():
    merger = SideMerger(lag_s=1.0, stale_s=5.0)
    merger.push("customer", [{"tc": 1.0}])
    merger.push("cashier", [{"tc": 20.0}, {"tc": 30.0}])
    assert [tc for tc, _, _ in merger.ready()] == [1.0, 20.0]


def test_tail_does_not_list_the_folder(tmp_path, monkeypatch):
    from pathlib import Path as RealPath

    writer = PlogWriter(tmp_path)
    tail = PlogTail(tmp_path, since=T0 - 1)
    writer.write(frame_record(T0, T0, 1, (10, 10), [person()]))

    def no_listing(self):
        raise AssertionError("the whole folder was listed")

    monkeypatch.setattr(RealPath, "iterdir", no_listing)
    assert [record["seq"] for record in tail.read()] == [1]


def test_tail_reads_a_minute_opened_again_after_it_was_packed(tmp_path):
    first = PlogWriter(tmp_path)
    tail = PlogTail(tmp_path, since=T0 - 1)
    first.write(frame_record(T0, T0, 1, (10, 10), [person()]))
    first.close()                                          # packed
    assert [record["seq"] for record in tail.read(now=T0 + 10)] == [1]
    again = PlogWriter(tmp_path)                           # the camera worker restarted within the minute
    again.write(frame_record(T0 + 5, T0 + 5, 2, (10, 10), [person()]))
    assert [record["seq"] for record in tail.read(now=T0 + 10)] == [2]


def test_merge_drops_what_a_side_brings_after_it_was_given_up_on():
    merger = SideMerger(lag_s=1.0, stale_s=5.0)
    merger.push("customer", [{"tc": 1.0}])
    merger.push("cashier", [{"tc": 20.0}, {"tc": 30.0}])
    assert [tc for tc, _, _ in merger.ready()] == [1.0, 20.0]
    merger.push("customer", [{"tc": 15.0}, {"tc": 31.0}])   # it comes back with frames older than what went out
    merger.push("cashier", [{"tc": 34.0}])
    assert [tc for tc, _, _ in merger.ready()] == [30.0]


def test_read_sides_streams_both_sides_in_capture_order(tmp_path):
    import types

    from app.desk.plog import read_sides

    for side, offset in (("cashier", 0.0), ("customer", 0.3)):
        writer = PlogWriter(tmp_path / side)
        for index in range(5):
            writer.write(frame_record(T0 + index, T0 + index + offset, index, (10, 10), [person()]))
        writer.write(frame_record(T0 + 9, None, 9, (10, 10), [person()]))
        writer.close()
    stream = read_sides(tmp_path, T0 - 1, T0 + 100)
    assert isinstance(stream, types.GeneratorType)
    found = [(tc, side) for tc, side, _ in stream]
    assert [side for _, side in found] == ["cashier", "customer"] * 5
    assert [tc for tc, _ in found] == sorted(tc for tc, _ in found)
