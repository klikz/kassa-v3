"""Perception log: what one camera of a desk saw in each frame (people, their boxes and 65 keypoints), one JSON line
per frame in a file per UTC minute. The finished minutes are gzipped. The desk logic reads these instead of the video,
so it can be run again over past days without the GPU."""

from __future__ import annotations

import gzip
import json
import shutil
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

MINUTE_FORMAT = "%Y%m%d-%H%M"
PRUNE_EVERY_S = 3600.0


def _minute(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime(MINUTE_FORMAT)


def _minute_start(name: str) -> float | None:
    stem = name.split(".", 1)[0]
    try:
        return datetime.strptime(stem, MINUTE_FORMAT).replace(tzinfo=UTC).timestamp()
    except ValueError:
        return None


def _person(item: dict) -> dict:
    found = {
        "id": None if item.get("id") is None else int(item["id"]),
        "box": [int(round(float(value))) for value in item["box"]],
        "conf": round(float(item["conf"]), 2),
        "kp": [
            [int(round(float(x))), int(round(float(y))), round(float(score), 2)]
            for x, y, score in item["kp"]
        ],
    }
    who = item.get("who")
    if who:
        # Who and where the vision process takes them for (app/vision/plogstage.py).
        found["who"] = who
    return found


def frame_record(
    t: float, tc: float | None, seq: int, size: tuple[int, int], people: list[dict]
) -> dict:
    """`people`: `{"id", "box", "conf", "kp"}` with `kp` 65 rows of x, y, score (none on the general camera), and
    optionally `who`: `{pid, name, role, method, staff, gid, sid, db, side, till, edge, floored, waiting}`."""
    return {
        "t": round(t, 3),
        "tc": None if tc is None else round(tc, 3),
        "seq": int(seq),
        "wh": [int(size[0]), int(size[1])],
        "people": [_person(item) for item in people],
    }


def _pack(path: Path) -> None:
    """`x.jsonl` to `x.jsonl.gz`, through a partial file so a crash leaves the plain one."""
    target = path.with_name(path.name + ".gz")
    partial = path.with_name(path.name + ".gz.part")
    with path.open("rb") as source, gzip.open(partial, "wb") as out:
        shutil.copyfileobj(source, out)
    partial.replace(target)
    path.unlink()


class PlogWriter:
    def __init__(self, folder: Path, keep_days: int = 14, idle_every_s: float = 1.0) -> None:
        self.folder = Path(folder)
        self.keep_days = keep_days
        self.idle_every_s = idle_every_s
        self.minute: str | None = None
        self.file = None
        self.last_idle: float | None = None
        self.next_prune = 0.0

    def write(self, record: dict) -> None:
        t = float(record["t"])
        if not record["people"]:
            if self.last_idle is not None and t - self.last_idle < self.idle_every_s:
                return
            self.last_idle = t
        if t >= self.next_prune:
            self.next_prune = t + PRUNE_EVERY_S
            self.prune(t)
        minute = _minute(t)
        if minute != self.minute:
            self._open(minute)
        self.file.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.file.flush()

    def _open(self, minute: str) -> None:
        self._close_file()
        self.folder.mkdir(parents=True, exist_ok=True)
        current = f"{minute}.jsonl"
        for left in self.folder.glob("*.jsonl"):
            if left.name != current:
                _pack(left)
        packed = self.folder / f"{current}.gz"
        if packed.is_file():
            # This minute was already closed (a writer made again within it): carry on from what it holds.
            plain = self.folder / current
            if not plain.is_file():
                with plain.open("wb") as out:
                    try:
                        with gzip.open(packed, "rb") as source:
                            shutil.copyfileobj(source, out)
                    except (OSError, EOFError):
                        pass
            packed.unlink()
        self.minute = minute
        self.file = (self.folder / current).open("a", encoding="utf-8")

    def _close_file(self) -> None:
        if self.file is None:
            return
        self.file.close()
        self.file = None
        path = self.folder / f"{self.minute}.jsonl"
        if path.is_file():
            _pack(path)

    def prune(self, now: float) -> None:
        if not self.folder.is_dir():
            return
        oldest = now - timedelta(days=self.keep_days).total_seconds()
        for path in self.folder.iterdir():
            start = _minute_start(path.name)
            if start is not None and start < oldest and path.name.split(".", 1)[0] != self.minute:
                path.unlink(missing_ok=True)

    def close(self) -> None:
        self._close_file()
        self.minute = None


def _lines(path: Path) -> Iterator[str]:
    try:
        if path.name.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as file:
                yield from file
        else:
            with path.open("r", encoding="utf-8") as file:
                yield from file
    except (OSError, EOFError, UnicodeDecodeError):
        return


def read_range(folder: Path, start: float, end: float) -> Iterator[dict]:
    """The records with `start <= t <= end`, oldest first. A line that is not whole JSON (the writer stopped
    mid-line) is skipped."""
    folder = Path(folder)
    if not folder.is_dir():
        return
    picked: dict[str, Path] = {}
    for path in folder.iterdir():
        if not (path.name.endswith(".jsonl") or path.name.endswith(".jsonl.gz")):
            continue
        begins = _minute_start(path.name)
        if begins is None or begins + 60 < start or begins > end:
            continue
        stem = path.name.split(".", 1)[0]
        if stem not in picked or path.name.endswith(".jsonl"):
            picked[stem] = path
    for stem in sorted(picked):
        records = []
        for line in _lines(picked[stem]):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and start <= float(record.get("t", -1)) <= end:
                records.append(record)
        yield from sorted(records, key=lambda record: record["t"])


class PlogTail:
    """New records of one camera side's log as it grows, oldest first, from `since` on. Only the minutes from the
    oldest one not yet finished up to now are looked at (never the whole folder: it holds two weeks of minutes). The
    current minute's file is read on from where the last read stopped (a line not yet whole waits); a minute packed
    meanwhile is read on from its gzip past the lines already given, and one opened again by a restarted camera
    worker is read on past them too."""

    def __init__(self, folder: Path, since: float) -> None:
        self.folder = Path(folder)
        self.since = since
        self.cursor = datetime.fromtimestamp(since, UTC).replace(second=0, microsecond=0)
        self.offsets: dict[str, int] = {}
        self.lines: dict[str, int] = {}
        self.done: set[str] = set()

    def read(self, now: float | None = None) -> list[dict]:
        last = datetime.fromtimestamp(now if now is not None else time.time(), UTC).replace(
            second=0, microsecond=0
        )
        found: list[dict] = []
        minute = self.cursor
        settled = True
        while minute <= last:
            stem = minute.strftime(MINUTE_FORMAT)
            plain = self.folder / f"{stem}.jsonl"
            packed = self.folder / f"{stem}.jsonl.gz"
            if plain.is_file():
                lines = self._plain_lines(stem, plain)
                settled = False
            elif packed.is_file() and stem not in self.done:
                lines = self._packed_lines(stem, packed)
            else:
                lines = []
                # A minute well past with no file (the camera was off) or already read whole needs no more looks.
                if stem not in self.done and minute >= last - timedelta(minutes=2):
                    settled = False
            if settled and minute < last:
                self.cursor = minute + timedelta(minutes=1)
            for line in lines:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and float(record.get("t", -1)) >= self.since:
                    found.append(record)
            minute += timedelta(minutes=1)
        return sorted(found, key=lambda record: record["t"])

    def _packed_lines(self, stem: str, path: Path) -> list[str]:
        given = self.lines.get(stem, 0)
        whole = list(_lines(path))
        self.done.add(stem)
        self.lines[stem] = len(whole)
        return [line for line in whole[given:] if line.endswith("\n")]

    def _plain_lines(self, stem: str, path: Path) -> list[str]:
        if stem in self.done:
            # Packed, read whole, and opened again: go on past the lines already given.
            self.done.discard(stem)
            self.offsets[stem] = self._offset_after(path, self.lines.get(stem, 0))
        try:
            with path.open("rb") as file:
                file.seek(self.offsets.get(stem, 0))
                chunk = file.read()
        except OSError:
            return []
        cut = chunk.rfind(b"\n")
        if cut < 0:
            return []
        complete = chunk[: cut + 1]
        self.offsets[stem] = self.offsets.get(stem, 0) + len(complete)
        lines = complete.decode("utf-8", errors="replace").splitlines(keepends=True)
        self.lines[stem] = self.lines.get(stem, 0) + len(lines)
        return lines

    @staticmethod
    def _offset_after(path: Path, count: int) -> int:
        offset = 0
        try:
            with path.open("rb") as file:
                for _ in range(count):
                    line = file.readline()
                    if not line.endswith(b"\n"):
                        break
                    offset += len(line)
        except OSError:
            return 0
        return offset


class SideMerger:
    """Both camera sides' records in capture-time order. A record is given out only once every side still writing
    has gone `lag_s` past it, so a side running behind cannot slip an earlier frame in later. A side whose newest
    record is `stale_s` behind the others' (its camera is down) is not waited for."""

    def __init__(self, lag_s: float = 1.0, stale_s: float = 5.0) -> None:
        self.lag_s = lag_s
        self.stale_s = stale_s
        self.newest: dict[str, float] = {}
        self.waiting: list[tuple[float, str, dict]] = []
        # Everything up to here went out: what a side brings later than this (it was given up on) is dropped.
        self.mark: float | None = None
        self.dropped = 0

    def push(self, side: str, records: list[dict]) -> None:
        for record in records:
            if record.get("tc") is None:
                continue
            tc = float(record["tc"])
            self.newest[side] = max(self.newest.get(side, tc), tc)
            if self.mark is not None and tc <= self.mark:
                self.dropped += 1
                continue
            self.waiting.append((tc, side, record))

    def ready(self) -> list[tuple[float, str, dict]]:
        if not self.newest:
            return []
        latest = max(self.newest.values())
        alive = [value for value in self.newest.values() if latest - value <= self.stale_s]
        mark = min(alive) - self.lag_s
        if self.mark is not None:
            mark = max(mark, self.mark)
        self.mark = mark
        self.waiting.sort(key=lambda item: item[0])
        out = [item for item in self.waiting if item[0] <= mark]
        self.waiting = [item for item in self.waiting if item[0] > mark]
        return out


def read_sides(
    folder: Path, start: float, end: float, sides: tuple[str, ...] = ("cashier", "customer")
) -> Iterator[tuple[float, str, dict]]:
    """Both camera sides' records of `[start, end]` with a capture time, as `(tc, side, record)` in capture-time
    order, streamed a minute file at a time (a day of a desk's records does not fit in memory)."""
    import heapq

    def side_stream(side: str):
        for record in read_range(Path(folder) / side, start, end):
            if record.get("tc") is not None:
                yield float(record["tc"]), side, record

    yield from heapq.merge(*(side_stream(side) for side in sides), key=lambda item: item[0])
