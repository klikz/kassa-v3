"""Stol hodisalarini saqlangan oynalarda qayta o'ynatib o'lchash (har o'zgarishdan oldin/keyin).

    # oyna qo'shish (yozuvlardan kesiladi, data/replay/<nom>/ ga)
    uv run python -m tools.replay_check add-session s390 --sid 390 --expect handshake@48
    uv run python -m tools.replay_check add-window w1508 --from "2026-11-30 15:08" \\
        --to "2026-11-30 15:10" --from-reviews
    uv run python -m tools.replay_check add-staged --take 4

    uv run python -m tools.replay_check list
    uv run python -m tools.replay_check run                 # barcha oynalar
    uv run python -m tools.replay_check run --case s390 --md docs/qabul/replay.md

`run` har oynani `vision --dry-run` bilan o'ynatadi (baza o'zgarmaydi, Redis 9-baza) va
`app/logic/replaycheck.py` bilan kutilgan hodisalarga solishtiradi. Natija
`data/replay/results/` ga yoziladi va oldingi o'lchov bilan farqi ko'rsatiladi.

Kutilgan hodisa: `tur@soniya` (video boshidan) yoki `tur` (klipning istalgan joyida);
turlar: hand_contact, handshake, money_transfer, item_transfer, desk_take, desk_put, desk_cross.
`--from-reviews`: oynadagi admin "to'g'ri" deb baholagan hodisalar kutilganlarga qo'shiladi;
"noto'g'ri" baholanganlar kutilmaydi (topilsa soxta).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "data" / "replay"
CASES = REPLAY / "cases.json"
RESULTS = REPLAY / "results"
WIDTH = 2560  # eng katta tahlil eni (vision sozlamalari)
REDIS_DB = "redis://localhost:6379/9"  # jonli Redis bilan to'qnashmaslik uchun


def load_cases() -> dict[str, dict[str, Any]]:
    if not CASES.exists():
        return {}
    return {c["name"]: c for c in json.loads(CASES.read_text())["cases"]}


def save_cases(cases: dict[str, dict[str, Any]]) -> None:
    REPLAY.mkdir(parents=True, exist_ok=True)
    CASES.write_text(json.dumps({"cases": list(cases.values())}, ensure_ascii=False, indent=2))


def parse_expect(items: list[str]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        kind, _, at = it.partition("@")
        out.append({"kind": kind, "at": float(at) if at else None})
    return out


def _local(dt: datetime) -> datetime:
    """Bazadagi vaqt (UTC) -> yozuv fayllari nomidagi mahalliy vaqt (tz siz)."""
    return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt


def cut_window(name: str, start: datetime, end: datetime) -> dict[str, str]:
    """Har kamera yozuvidan [start, end] ni aniq kesadi (qayta kodlab: kameralar sinxron)."""
    from app.capture.recorder import find_segments

    out_dir = REPLAY / name
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for cam_dir in sorted((ROOT / "data" / "recordings").iterdir()):
        segs = find_segments(cam_dir, start, end)
        if not segs:
            print(f"  {cam_dir.name}: yozuv yo'q")
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".ffconcat", delete=False) as f:
            f.write("ffconcat version 1.0\n")
            for s in segs:
                f.write(f"file '{s.path.resolve().as_posix()}'\n")
            listfile = f.name
        out = out_dir / f"{cam_dir.name}.mp4"
        offset = max(0.0, (start - segs[0].start).total_seconds())
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "concat", "-safe", "0", "-i", listfile,
               "-ss", f"{offset:.3f}", "-t", f"{(end - start).total_seconds():.3f}",
               "-vf", f"scale='min({WIDTH},iw)':-2", "-an",
               "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", str(out)]  # fmt: skip
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if r.returncode != 0:  # NVENC yo'q bo'lsa protsessorda
                cmd[cmd.index("h264_nvenc")] = "libx264"
                cmd[cmd.index("-preset") + 1] = "veryfast"
                cmd[cmd.index("-cq")] = "-crf"
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        finally:
            os.unlink(listfile)
        if r.returncode != 0:
            print(f"  {cam_dir.name}: kesilmadi: {r.stderr.strip()[-200:]}")
            continue
        files[cam_dir.name] = str(out.relative_to(ROOT))
        print(f"  {cam_dir.name}: {out.relative_to(ROOT)}")
    return files


def reviewed_expect(start: datetime, end: datetime) -> tuple[list[dict], list[str]]:
    """Admin baholagan hodisalardan kutilganlar; qolganlari ma'lumot uchun ro'yxat."""
    from sqlalchemy import select

    from app.storage.db import SessionLocal
    from app.storage.models import Event, EventReview

    a, b = start.astimezone(), end.astimezone()
    expect, info = [], []
    with SessionLocal() as db:
        for e in db.scalars(select(Event).where(Event.at >= a, Event.at <= b).order_by(Event.at)):
            revs = list(db.scalars(select(EventReview).where(EventReview.event_id == e.id)
                                   .order_by(EventReview.id)))  # fmt: skip
            rel = round((e.at - a).total_seconds(), 1)
            last = revs[-1] if revs else None
            verdicts = {r.correct for r in revs}
            tag = ("baholanmagan" if not revs else "zid baholar" if len(verdicts) > 1
                   else "to'g'ri" if last.correct else "noto'g'ri")  # fmt: skip
            info.append(f"#{e.id} {e.type.value}@{rel} ({e.status.value}, {e.camera_id}): {tag}")
            if revs and len(verdicts) == 1 and last.correct:
                kind = (last.corrected_type or e.type).value
                expect.append({"kind": kind, "at": rel, "note": f"#{e.id}"})
    return _dedupe(expect), info


def _dedupe(expect: list[dict], gap: float = 3.0) -> list[dict]:
    """Ikki kamera yozgan bitta hodisa: bir turdagi yaqin kutilganlar birlashadi."""
    from app.logic.replaycheck import family

    out: list[dict] = []
    for e in sorted(expect, key=lambda x: (x["at"] is None, x["at"] or 0)):
        prev = next((o for o in out if family(o["kind"]) == family(e["kind"])
                     and o["at"] is not None and e["at"] is not None
                     and abs(o["at"] - e["at"]) <= gap), None)  # fmt: skip
        if prev:
            prev["note"] = f"{prev.get('note', '')} {e.get('note', '')}".strip()
        else:
            out.append(dict(e))
    return out


def add_case(name: str, start: datetime, end: datetime, expect: list[dict], source: str,
             note: str, from_reviews: bool) -> None:  # fmt: skip
    print(f"{name}: {start:%Y-%m-%d %H:%M:%S} - {end:%H:%M:%S}")
    if from_reviews:
        rev, info = reviewed_expect(start, end)
        for line in info:
            print("  ", line)
        expect = expect + rev
    files = cut_window(name, _local(start), _local(end))
    if not files:
        raise SystemExit("hech bir kamera yozuvi topilmadi")
    cases = load_cases()
    cases[name] = {"name": name, "source": source, "note": note,
                   "window": [start.isoformat(), end.isoformat()], "files": files,
                   "duration": round((end - start).total_seconds(), 1),
                   "expect": expect}  # fmt: skip
    save_cases(cases)
    print(f"saqlandi: {len(expect)} kutilgan hodisa ->", CASES.relative_to(ROOT))


def _tz(s: str) -> datetime:
    return datetime.fromisoformat(s).astimezone()


def cmd_add_window(a: argparse.Namespace) -> None:
    add_case(a.name, _tz(a.start), _tz(a.end), parse_expect(a.expect), "oyna", a.note,
             a.from_reviews)  # fmt: skip


def cmd_add_session(a: argparse.Namespace) -> None:
    from app.storage.db import SessionLocal
    from app.storage.models import PersonSession

    with SessionLocal() as db:
        s = db.get(PersonSession, a.sid)
        if s is None or s.ended_at is None:
            raise SystemExit("sessiya topilmadi yoki hali yopilmagan")
        start = s.started_at - timedelta(seconds=a.pad)
        end = s.ended_at + timedelta(seconds=a.pad)
    add_case(a.name or f"s{a.sid}", start, end, parse_expect(a.expect), f"sessiya S{a.sid}",
             a.note, a.from_reviews)  # fmt: skip


def cmd_add_staged(a: argparse.Namespace) -> None:
    from app.logic.deskeval import EXPECTED, EXPECTED_HAND_TYPE
    from app.storage.db import SessionLocal
    from app.storage.models import StagedTake

    with SessionLocal() as db:
        t = db.get(StagedTake, a.take)
        if t is None or t.ended_at is None:
            raise SystemExit("yozuv topilmadi yoki tugamagan")
        kind = EXPECTED_HAND_TYPE.get(t.scenario) or EXPECTED.get(t.scenario)
        expect = [{"kind": kind, "at": None}] if kind else []
        if a.expect:  # sahnada bir necha marta takrorlangan bo'lsa aniq vaqtlar
            expect = parse_expect(a.expect)
        start = t.started_at - timedelta(seconds=a.pad)
        end = t.ended_at + timedelta(seconds=a.pad)
        note = f"{t.scenario}; {t.note}".strip("; ")
    add_case(a.name or f"staged{a.take}", start, end, expect, f"sahna #{a.take}",
             note or a.note, False)  # fmt: skip


def cmd_list(_a: argparse.Namespace) -> None:
    for c in load_cases().values():
        exp = ", ".join(f"{e['kind']}@{e['at']}" for e in c["expect"]) or "hodisa kutilmaydi"
        print(f"{c['name']:12} {c['duration']:6.0f} s  {c['source']:14} {exp}")


def run_vision(case: dict[str, Any], log: Path, flags: list[str] | None = None
               ) -> tuple[Path, dict[str, Any]]:  # fmt: skip
    """Video -> perception log. Qaytaradi: (log papkasi, vision hisoboti)."""
    plog = log.with_suffix("")
    shutil.rmtree(plog, ignore_errors=True)
    cmd = [sys.executable, "-m", "app.vision.main", "--dry-run", "--report",
           "--duration", str(max(5.0, case["duration"] - 0.5)), "--plog-dir", str(plog),
           *(flags or [])]  # fmt: skip
    for cam, path in case["files"].items():
        cmd += ["--files", f"{cam}={ROOT / path}"]  # fmt: skip
    env = {**os.environ, "REDIS_URL": REDIS_DB}
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=fh, text=True,
                           timeout=case["duration"] + 900, check=False)  # fmt: skip
    if not plog.is_dir():
        raise RuntimeError(f"perception log yo'q, jurnal: {log}")
    try:
        report = json.loads(r.stdout[r.stdout.index("{") :])
    except ValueError:
        report = {}
    return plog, report


def replay(case: dict[str, Any], log: Path, flags: list[str] | None = None
           ) -> tuple[list[dict[str, Any]], dict[str, Any]]:  # fmt: skip
    """Video -> log -> dvigatel: hodisalar (oyna boshidan soniyalarda) va vision hisoboti."""
    from app.desk.desk import replay as run_desk
    from app.desk.judge import active_weights
    from app.desk.plog import read_range
    from app.vision.models import MODELS_DIR
    from tools.desk_replay import load_till, merged, to_records

    plog, report = run_vision(case, log, flags)
    t = load_till(case.get("till"), {})
    folders = {s: plog / c for s, c in t.cams.items()}
    starts = [r["t"] for c in plog.iterdir() for r in list(read_range(c, 0, 4e9))[:1]]
    if not starts:
        return [], report
    t0 = min(starts)
    sessions = run_desk(merged(folders, t0 - 1, t0 + case["duration"] + 60), t.config,
                        active_weights(MODELS_DIR / "judge"))  # fmt: skip
    return to_records(sessions, t0), report


def measure(cases: dict[str, dict], flags: list[str]
            ) -> tuple[dict[str, Any], list[dict[str, Any]]]:  # fmt: skip
    """Barcha oynalar bo'yicha yig'indi va vision hisobotlari (`tools.compare_models`)."""
    from app.logic.replaycheck import Expect, Got, match_case, summarize

    per, reports = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for name, c in cases.items():
            recs, rep = replay(c, Path(tmp) / f"{name}.log", flags)
            exp = [Expect(e["kind"], e.get("at"), e.get("tol", 4.0), e.get("note", ""))
                   for e in c["expect"]]  # fmt: skip
            got = [Got.from_record(r) for r in recs]
            per[name] = {f"stage{i}": match_case(exp, got, stage2=i == 2) for i in (1, 2)}
            reports.append(rep)
    return summarize(per), reports


def cmd_run(a: argparse.Namespace) -> None:
    from app.logic.replaycheck import Expect, Got, match_case, summarize, to_markdown

    cases = load_cases()
    names = a.case or list(cases)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RESULTS / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    per_case, raw = {}, {}
    for n in names:
        c = cases[n]
        print(f"{n}: {c['duration']:.0f} s o'ynatilmoqda...", flush=True)
        recs, _report = replay(c, run_dir / f"{n}.log")
        raw[n] = recs
        exp = [Expect(e["kind"], e.get("at"), e.get("tol", 4.0), e.get("note", ""))
               for e in c["expect"]]  # fmt: skip
        got = [Got.from_record(r) for r in recs]
        per_case[n] = {"stage1": match_case(exp, got, stage2=False),
                       "stage2": match_case(exp, got, stage2=True)}  # fmt: skip
        for r in recs:
            print(f"   {r['start']:6.1f}s {r['kind']:12} -> {r['verdict']:9} {r['type']:14} "
                  f"{'+'.join(r['cams'])} {r.get('reason') or ''}")  # fmt: skip
    total = summarize(per_case)
    previous = None
    if not a.case:  # faqat to'liq o'lchovlar solishtiriladi
        olds = sorted(p for p in RESULTS.glob("*/summary.json") if p.parent != run_dir)
        for p in reversed(olds):
            d = json.loads(p.read_text())
            if d.get("full"):
                previous = d["total"]
                break
    md = f"# Qayta o'ynatish tekshiruvi ({stamp})\n\n" + to_markdown(per_case, total, previous)
    (run_dir / "summary.json").write_text(json.dumps(
        {"full": not a.case, "cases": per_case, "total": total, "events": raw},
        ensure_ascii=False, indent=2))  # fmt: skip
    (run_dir / "summary.md").write_text(md)
    print()
    print(md)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--expect", action="append", default=[], help="tur@soniya yoki tur")
        p.add_argument("--note", default="")
        p.add_argument("--from-reviews", action="store_true",
                       help="admin baholagan hodisalardan kutilganlar")  # fmt: skip

    p = sub.add_parser("add-window")
    p.add_argument("name")
    p.add_argument("--from", dest="start", required=True, help="2026-11-30 15:08:00")
    p.add_argument("--to", dest="end", required=True)
    common(p)
    p.set_defaults(fn=cmd_add_window)
    p = sub.add_parser("add-session")
    p.add_argument("name", nargs="?")
    p.add_argument("--sid", type=int, required=True)
    p.add_argument("--pad", type=float, default=5.0)
    common(p)
    p.set_defaults(fn=cmd_add_session)
    p = sub.add_parser("add-staged")
    p.add_argument("name", nargs="?")
    p.add_argument("--take", type=int, required=True)
    p.add_argument("--pad", type=float, default=2.0)
    common(p)
    p.set_defaults(fn=cmd_add_staged)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    p = sub.add_parser("run")
    p.add_argument("--case", action="append", help="faqat shu oyna(lar)")
    p.add_argument("--md", help="hisobotni shu faylga ham yozish")
    p.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
