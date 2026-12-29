"""신고 목록 읽기 (ARG-351). 읽기 전용이다."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Iterable

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from argos.models.classification_report import ClassificationReport
from argos.models.entity_alias import EntityAlias
from argos.models.tech_event import TechEvent
from argos.services.event_resolution import resolve_events

# 살아남은 사건과 거기로 합쳐진 사건들에 달린 기사의 시각 범위. 시각 칸은
# correct-events가 기간을 거르는 것(brain/recluster_input)과 같다.
_DOCUMENT_SPAN_SQL = text(
    """
    WITH RECURSIVE family AS (
        SELECT id FROM tech_events WHERE id = :event_id
        UNION
        SELECT e.id FROM tech_events e JOIN family f ON e.merged_into_id = f.id
    )
    SELECT MIN(COALESCE(t.published_at, t.created_at)) AS first_at,
           MAX(COALESCE(t.published_at, t.created_at)) AS last_at
    FROM event_documents d
    JOIN tech_items t ON t.id = d.tech_item_id
    WHERE d.event_id IN (SELECT id FROM family)
    """
)


@dataclass(frozen=True)
class EventSpan:
    """살아남은 사건의 제목·날짜와, 사건·기사를 모두 담는 교정 기간 (UTC 날짜)."""

    title: str
    date: date
    start: date
    end: date


async def reports_table_exists(session: AsyncSession) -> bool:
    found = await session.scalar(
        text("SELECT to_regclass('public.classification_reports') IS NOT NULL")
    )
    return found is True


async def load_reports(session: AsyncSession) -> list[ClassificationReport]:
    """모든 신고, 새 것부터."""
    rows = await session.scalars(
        select(ClassificationReport).order_by(
            ClassificationReport.reported_at.desc(),
            ClassificationReport.created_at.desc(),
            ClassificationReport.id,
        )
    )
    return list(rows)


async def alias_ids(session: AsyncSession) -> set[uuid.UUID]:
    """지금 다른 이름에 합쳐져 있는 이름."""
    return set(await session.scalars(select(EntityAlias.alias_entity_id)))


def _utc_date(moment: datetime) -> date:
    return moment.astimezone(timezone.utc).date()


async def event_spans(
    session: AsyncSession, event_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, EventSpan]:
    """신고에 적힌 사건 id -> 지금 살아남은 사건의 정보. 없는 사건은 빠진다."""
    survivors = await resolve_events(session, set(event_ids))
    out: dict[uuid.UUID, EventSpan] = {}
    for event_id, survivor in survivors.items():
        event = (
            await session.execute(
                select(TechEvent.title, TechEvent.occurred_at).where(TechEvent.id == survivor)
            )
        ).one_or_none()
        if event is None:
            continue
        first_at, last_at = (
            await session.execute(_DOCUMENT_SPAN_SQL, {"event_id": survivor})
        ).one()
        moments = [m for m in (event.occurred_at, first_at, last_at) if m is not None]
        out[event_id] = EventSpan(
            title=(event.title or "").strip() or "제목 없음",
            date=_utc_date(event.occurred_at),
            start=_utc_date(min(moments)),
            end=_utc_date(max(moments)),
        )
    return out
