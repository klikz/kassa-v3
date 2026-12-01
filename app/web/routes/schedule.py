"""Ish jadvali va bayramlar (admin)."""

from __future__ import annotations

from datetime import date, datetime, time

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.logic.schedule import HolidayRule, Interval, is_work_time
from app.storage.audit import audit
from app.storage.models import Holiday, Schedule
from app.web.deps import AdminUser, CurrentUser, Db

router = APIRouter(prefix="/api/schedule", tags=["schedule"])


class IntervalIO(BaseModel):
    weekday: int = Field(ge=0, le=6)
    start: time
    end: time

    @model_validator(mode="after")
    def _not_empty(self) -> IntervalIO:
        if self.start == self.end:
            raise ValueError("Boshlanish va tugash vaqti bir xil bo'lmasin")
        return self


class HolidayIn(BaseModel):
    day: date
    name: str = Field(default="", max_length=128)
    is_workday: bool = False
    start: time | None = None
    end: time | None = None


class HolidayOut(HolidayIn):
    id: int
    model_config = {"from_attributes": True}


class ScheduleOut(BaseModel):
    weekly: list[IntervalIO]
    holidays: list[HolidayOut]
    now_is_work_time: bool
    now: datetime


def load_schedule(db: Session) -> tuple[list[Interval], list[HolidayRule]]:
    weekly = [Interval(s.weekday, s.start, s.end) for s in db.scalars(select(Schedule))]
    hols = [HolidayRule(h.day, h.is_workday, h.start, h.end) for h in db.scalars(select(Holiday))]
    return weekly, hols


def _out(db: Session) -> ScheduleOut:
    weekly, hols = load_schedule(db)
    now = datetime.now()
    rows = db.scalars(select(Schedule).order_by(Schedule.weekday, Schedule.start))
    return ScheduleOut(
        weekly=[IntervalIO(weekday=s.weekday, start=s.start, end=s.end) for s in rows],
        holidays=[
            HolidayOut.model_validate(h) for h in db.scalars(select(Holiday).order_by(Holiday.day))
        ],
        now_is_work_time=is_work_time(now, weekly, hols),
        now=now,
    )


@router.get("", response_model=ScheduleOut)
def get_schedule(_: CurrentUser, db: Db) -> ScheduleOut:
    return _out(db)


@router.put("/weekly", response_model=ScheduleOut)
def put_weekly(body: list[IntervalIO], p: AdminUser, db: Db) -> ScheduleOut:
    for s in db.scalars(select(Schedule)):
        db.delete(s)
    for i in body:
        db.add(Schedule(weekday=i.weekday, start=i.start, end=i.end))
    audit(db, p.user, "schedule_update", "schedule", None, {"intervals": len(body)})
    db.commit()
    return _out(db)


@router.post("/holidays", response_model=HolidayOut, status_code=201)
def add_holiday(body: HolidayIn, p: AdminUser, db: Db) -> Holiday:
    if db.scalar(select(Holiday).where(Holiday.day == body.day)):
        raise HTTPException(status.HTTP_409_CONFLICT, "Bu kun allaqachon qo'shilgan")
    h = Holiday(**body.model_dump())
    db.add(h)
    db.flush()
    audit(db, p.user, "holiday_add", "holiday", h.id, body.model_dump(mode="json"))
    db.commit()
    return h


@router.delete("/holidays/{holiday_id}", status_code=204)
def delete_holiday(holiday_id: int, p: AdminUser, db: Db) -> None:
    h = db.get(Holiday, holiday_id)
    if h is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Topilmadi")
    db.delete(h)
    audit(db, p.user, "holiday_delete", "holiday", holiday_id, {"day": str(h.day)})
    db.commit()
