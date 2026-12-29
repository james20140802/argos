"""ARG-351: 신고 목록 읽기 — DB 기반(없으면 self-skip)."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest

from argos.config import settings
from tests.conftest import db_reachable as _db_reachable

_DB_URL: str = settings.database_url

pytestmark = [
    pytest.mark.skipif(
        not _db_reachable(_DB_URL),
        reason="pgvector DB not reachable — skipping ARG-351 DB-backed tests",
    ),
    pytest.mark.asyncio,
]


def _at(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 3, day, hour, 30, tzinfo=timezone.utc)


@asynccontextmanager
async def _events():
    """살아남은 사건 <- 합쳐진 사건. 기사는 합쳐진 사건에도 달려 있다."""
    from sqlalchemy import delete
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    from argos.models.classification_report import ClassificationReport, ReportKind
    from argos.models.event_document import EventDocument
    from argos.models.tech_event import TechEvent
    from argos.models.tech_item import CategoryType, TechItem

    engine = create_async_engine(_DB_URL, poolclass=NullPool)
    Session = async_sessionmaker(bind=engine, expire_on_commit=False)
    sfx = uuid.uuid4().hex[:8]
    ns = type("NS", (), {})()
    item_ids: list[uuid.UUID] = []
    try:
        async with Session() as s:
            survivor = TechEvent(title=f"zzarg351 survivor {sfx}", occurred_at=_at(10, 23))
            s.add(survivor)
            await s.flush()
            dead = TechEvent(
                title=f"zzarg351 dead {sfx}", occurred_at=_at(12), merged_into_id=survivor.id
            )
            s.add(dead)
            await s.flush()
            # published_at이 없으면 created_at — correct-events와 같은 시각.
            dates = [(survivor.id, _at(8), _at(20)), (dead.id, None, _at(14, 1))]
            for event_id, published, created in dates:
                item = TechItem(
                    title=f"zzarg351 doc {sfx}",
                    source_url=f"https://e.example/zzarg351/{uuid.uuid4()}",
                    raw_content="x",
                    category=CategoryType.MAINSTREAM,
                    published_at=published,
                    created_at=created,
                )
                s.add(item)
                await s.flush()
                item_ids.append(item.id)
                s.add(EventDocument(event_id=event_id, tech_item_id=item.id))
            reports = [
                ClassificationReport(
                    kind=ReportKind.MIXED_EVENT, event_id=dead.id, target_name=dead.title,
                    before={}, after={}, reported_at=_at(21),
                ),
                ClassificationReport(
                    kind=ReportKind.MIXED_EVENT, event_id=None, target_name="zzarg351 gone",
                    before={}, after={}, reported_at=_at(22),
                ),
            ]
            s.add_all(reports)
            await s.commit()
        ns.survivor, ns.dead = survivor, dead
        ns.report_ids = [r.id for r in reports]
        yield Session, ns
    finally:
        async with Session() as s:
            if hasattr(ns, "report_ids"):
                await s.execute(
                    delete(ClassificationReport).where(ClassificationReport.id.in_(ns.report_ids))
                )
                await s.execute(delete(TechItem).where(TechItem.id.in_(item_ids)))
                await s.execute(delete(TechEvent).where(TechEvent.id == ns.dead.id))
                await s.execute(delete(TechEvent).where(TechEvent.id == ns.survivor.id))
                await s.commit()
        await engine.dispose()


async def test_reports_newest_first_and_event_span_covers_merged_documents() -> None:
    from argos.services import report_query

    async with _events() as (Session, ns):
        async with Session() as s:
            assert await report_query.reports_table_exists(s) is True
            rows = [r for r in await report_query.load_reports(s) if r.id in ns.report_ids]
            spans = await report_query.event_spans(s, [ns.dead.id])
    assert [r.id for r in rows] == ns.report_ids[::-1]
    span = spans[ns.dead.id]
    assert span.title == ns.survivor.title
    assert span.date == _at(10).date()
    assert (span.start, span.end) == (_at(8).date(), _at(14).date())
