"""이어진 사건 후보 읽기의 DB 통합 테스트 (ARG-341).

툼스톤 사건을 빼고 별칭을 대표로 접는지, 읽기 전후 행 수가 같은지 본다. 패턴은
``test_entity_aliases_db.py``와 같다. 키는 전부 ``zzarg341`` 접두어를 달고 끝나면
그 행만 지운다. Postgres가 없으면 통째로 skip한다.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from argos.brain.event_relation_candidates import eligible_pairs
from argos.brain.event_relation_store import load_event_features
from argos.config import settings
from argos.models.document_entity import DocumentEntity
from argos.models.entity import Entity
from argos.models.entity_alias import AliasRule, EntityAlias
from argos.models.event_document import EventDocument
from argos.models.tech_event import TechEvent
from argos.models.tech_item import CategoryType, TechItem
from tests.conftest import db_reachable as _db_reachable

_DB_URL: str = settings.database_url
_URL_PREFIX = "https://arg-341-relation-test.example.com/"
_KEY_LIKE = "zzarg341%"
_TITLE_LIKE = "ARG-341 relation%"

_CANON = "zzarg341model"
_ALIAS = "zzarg341 model"


@pytest.fixture(scope="module", autouse=True)
def _require_db():
    if not _db_reachable(_DB_URL):
        pytest.skip(
            "pgvector DB not reachable — skipping ARG-341 relation store DB "
            "integration test (start the Docker DB to run it)"
        )


@pytest.fixture
async def session_factory():
    engine = create_async_engine(_DB_URL, poolclass=NullPool)
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    try:
        yield factory
    finally:
        async with factory() as session:
            # 툼스톤의 self-FK가 RESTRICT라 흡수된 쪽을 먼저 지운다.
            await session.execute(
                delete(TechEvent).where(
                    TechEvent.title.like(_TITLE_LIKE),
                    TechEvent.merged_into_id.is_not(None),
                )
            )
            await session.execute(delete(TechEvent).where(TechEvent.title.like(_TITLE_LIKE)))
            await session.execute(
                delete(TechItem).where(TechItem.source_url.like(f"{_URL_PREFIX}%"))
            )
            await session.execute(delete(Entity).where(Entity.normalized_key.like(_KEY_LIKE)))
            await session.commit()
        await engine.dispose()


async def _seed(session) -> list[uuid.UUID]:
    """사건 3개(마지막은 첫 사건에 합쳐진 툼스톤). 앞의 둘은 별칭으로만 이름이 겹친다."""
    canonical = Entity(id=uuid.uuid4(), name="Zzarg341Model", normalized_key=_CANON)
    alias = Entity(id=uuid.uuid4(), name="Zzarg341 Model", normalized_key=_ALIAS)
    session.add_all([canonical, alias])
    await session.flush()
    session.add(
        EntityAlias(
            alias_entity_id=alias.id,
            canonical_entity_id=canonical.id,
            rule=AliasRule.MANUAL,
            evidence={},
        )
    )

    base = datetime(2026, 9, 1, tzinfo=timezone.utc)
    event_ids = [uuid.uuid4() for _ in range(3)]
    for i, (entity, event_id) in enumerate(
        zip([alias, canonical, canonical], event_ids)
    ):
        item = TechItem(
            id=uuid.uuid4(),
            title=f"ARG-341 relation item {i}",
            source_url=f"{_URL_PREFIX}{i}",
            raw_content="body",
            category=CategoryType.ALPHA,
            embedding=[1.0] + [0.0] * 767,
        )
        session.add(item)
        session.add(
            TechEvent(
                id=event_id,
                title=f"ARG-341 relation event {i}",
                occurred_at=base + timedelta(days=3 * i),
                merged_into_id=event_ids[0] if i == 2 else None,
            )
        )
        await session.flush()
        session.add(EventDocument(event_id=event_id, tech_item_id=item.id))
        session.add(DocumentEntity(tech_item_id=item.id, entity_id=entity.id))
    await session.commit()
    return event_ids


async def _row_counts(session) -> list[int]:
    return [
        await session.scalar(select(func.count()).select_from(model))
        for model in (TechEvent, EventDocument, DocumentEntity)
    ]


async def test_loader_skips_tombstones_folds_aliases_and_writes_nothing(session_factory):
    async with session_factory() as session:
        first, second, tombstone = await _seed(session)

    async with session_factory() as session:
        before = await _row_counts(session)

    async with session_factory() as session:
        await session.execute(text("SET TRANSACTION READ ONLY"))
        features = {f.event_id: f for f in await load_event_features(session)}

    async with session_factory() as session:
        assert await _row_counts(session) == before

    assert tombstone not in features
    assert features[first].names == frozenset({_CANON})
    assert features[second].names == frozenset({_CANON})
    assert features[first].centroid[0] == pytest.approx(1.0)
    (pair,) = eligible_pairs(
        [features[first], features[second]], min_gap_days=1.0, lookback_days=90.0
    )
    assert pair.shared_names == frozenset({_CANON})
