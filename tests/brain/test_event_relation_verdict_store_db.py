"""이어진 사건 판정 저장의 DB 통합 테스트 (ARG-342).

패턴은 ``test_event_relation_store_db.py``와 같다. 행은 ``ARG-342 relation`` 접두
제목·전용 URL·``zzarg342`` 이름 키로 심고 끝나면 그 행만 지운다(관계 행은 사건
CASCADE로 함께 지워진다). Postgres가 없으면 통째로 skip한다.
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, or_, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from argos.brain import event_relation_verdict_store as store
from argos.brain.event_relation_judge import judge_relations
from argos.config import settings
from argos.models.document_entity import DocumentEntity
from argos.models.entity import Entity
from argos.models.event_document import EventDocument
from argos.models.event_relation import EventRelation, RelationVerdict
from argos.models.tech_event import TechEvent
from argos.models.tech_item import CategoryType, TechItem
from tests.conftest import db_reachable as _db_reachable

_DB_URL: str = settings.database_url
_URL_PREFIX = "https://arg-342-relation-test.example.com/"
_KEY = "zzarg342model"
_TITLE_LIKE = "ARG-342 relation%"
# 다른 테스트가 남긴 사건보다 늦게 두어 상한 안에서 먼저 물리게 한다.
_BASE = datetime(2031, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(scope="module", autouse=True)
def _require_db():
    if not _db_reachable(_DB_URL):
        pytest.skip(
            "pgvector DB not reachable — skipping ARG-342 relation verdict DB "
            "integration test (start the Docker DB to run it)"
        )


async def _cleanup(factory) -> None:
    async with factory() as session:
        # 제목을 바꾸는 테스트가 중간에 죽어도 지워지게, 심은 문서를 가진 사건의
        # id를 먼저 모은다.
        ids = list(
            await session.scalars(
                select(EventDocument.event_id)
                .join(TechItem, TechItem.id == EventDocument.tech_item_id)
                .where(TechItem.source_url.like(f"{_URL_PREFIX}%"))
            )
        )
        mine = or_(TechEvent.id.in_(ids), TechEvent.title.like(_TITLE_LIKE))
        # 툼스톤의 self-FK가 RESTRICT라 흡수된 쪽을 먼저 지운다.
        await session.execute(
            delete(TechEvent).where(mine, TechEvent.merged_into_id.is_not(None))
        )
        await session.execute(delete(TechEvent).where(mine))
        await session.execute(
            delete(TechItem).where(TechItem.source_url.like(f"{_URL_PREFIX}%"))
        )
        await session.execute(delete(Entity).where(Entity.normalized_key == _KEY))
        await session.commit()


@pytest.fixture
async def session_factory():
    engine = create_async_engine(_DB_URL, poolclass=NullPool)
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    try:
        yield factory
    finally:
        await _cleanup(factory)
        await engine.dispose()


async def _seed(factory, count: int = 2) -> list[uuid.UUID]:
    """3일 간격의 사건 ``count``개. 이름이 겹치고 중심 유사도는 0.6이다."""
    async with factory() as session:
        entity = Entity(id=uuid.uuid4(), name="Zzarg342Model", normalized_key=_KEY)
        session.add(entity)
        await session.flush()
        ids = []
        for i in range(count):
            vector = [0.0] * 768
            vector[0], vector[1] = (1.0, 0.0) if i == 0 else (0.6, 0.8)
            item = TechItem(
                id=uuid.uuid4(),
                title=f"ARG-342 relation item {i}",
                source_url=f"{_URL_PREFIX}{i}",
                raw_content="body",
                category=CategoryType.ALPHA,
                embedding=vector,
            )
            event = TechEvent(
                id=uuid.uuid4(),
                title=f"ARG-342 relation event {i}",
                summary=f"summary {i}",
                occurred_at=_BASE + timedelta(days=3 * i),
            )
            session.add_all([item, event])
            await session.flush()
            session.add(EventDocument(event_id=event.id, tech_item_id=item.id))
            session.add(DocumentEntity(tech_item_id=item.id, entity_id=entity.id))
            ids.append(event.id)
        await session.commit()
    return ids


async def _rows(factory, ids) -> list[EventRelation]:
    async with factory() as session:
        result = await session.execute(
            select(EventRelation).where(
                or_(EventRelation.from_event_id.in_(ids), EventRelation.to_event_id.in_(ids))
            )
        )
        return list(result.scalars())


async def _save(factory, from_id, to_id, verdict=RelationVerdict.FOLLOWS, **kwargs) -> bool:
    values = {"reasoning": "r", "model": "m", "prompt_version": "1", "input_sha": "a" * 64}
    values.update(kwargs)
    async with factory() as session:
        saved = await store.save_verdict(
            session, from_id=from_id, to_id=to_id, verdict=verdict, **values
        )
        await session.commit()
    return saved


async def test_save_then_overwrite_keeps_one_row(session_factory):
    first, second = await _seed(session_factory)
    assert await _save(session_factory, first, second)
    (before,) = await _rows(session_factory, [first, second])

    assert await _save(
        session_factory, first, second, RelationVerdict.NOT_FOLLOWS,
        reasoning="r2", model="m2", prompt_version="2", input_sha="b" * 64,
    )

    (row,) = await _rows(session_factory, [first, second])
    assert row.id == before.id
    assert (row.verdict, row.reasoning, row.model, row.prompt_version, row.input_sha) == (
        RelationVerdict.NOT_FOLLOWS, "r2", "m2", "2", "b" * 64,
    )
    assert row.updated_at > before.updated_at


async def test_reverse_row_is_replaced(session_factory):
    first, second = await _seed(session_factory)
    async with session_factory() as session:
        session.add(
            EventRelation(
                from_event_id=second, to_event_id=first,
                verdict=RelationVerdict.FOLLOWS, reasoning="old", model="m",
                prompt_version="1", input_sha="a" * 64,
            )
        )
        await session.commit()

    assert await _save(session_factory, first, second)

    rows = await _rows(session_factory, [first, second])
    assert [(r.from_event_id, r.to_event_id) for r in rows] == [(first, second)]


async def test_tombstone_or_wrong_order_is_not_saved(session_factory):
    first, second, third = await _seed(session_factory, 3)

    assert not await _save(session_factory, second, first)
    async with session_factory() as session:
        (await session.get(TechEvent, third)).merged_into_id = second
        await session.commit()
    assert not await _save(session_factory, first, third)
    assert not await _save(session_factory, first, uuid.uuid4())

    assert await _rows(session_factory, [first, second, third]) == []


async def test_load_event_texts_skips_unnamed_and_merged(session_factory):
    ids = await _seed(session_factory, 5)
    named, blank, untitled, merged, stale = ids
    async with session_factory() as session:
        (await session.get(TechEvent, blank)).summary = "  "
        (await session.get(TechEvent, untitled)).title = None
        (await session.get(TechEvent, merged)).merged_into_id = named
        (await session.get(TechEvent, stale)).naming_stale = True
        await session.commit()

    async with session_factory() as session:
        assert await store.relation_table_exists(session)
        texts = await store.load_event_texts(session, ids)
        members = await store.load_member_ids(session, ids)

    assert texts == {
        named: store.EventText("ARG-342 relation event 0", "summary 0", "2031-01-01")
    }
    assert set(members) == set(ids)


class _Client:
    def __init__(self):
        self.queries = 0
        self.unloads = 0

    async def query(self, model_role, prompt, **kwargs):
        self.queries += 1
        return '{"verdict": "SEQUEL", "reason": "이어진 전개다."}'

    async def unload(self, model_role):
        self.unloads += 1


async def _documents(factory, ids) -> set[tuple[uuid.UUID, uuid.UUID]]:
    async with factory() as session:
        result = await session.execute(
            select(EventDocument.event_id, EventDocument.tech_item_id).where(
                EventDocument.event_id.in_(ids)
            )
        )
        return {tuple(row) for row in result.all()}


async def _events(factory, ids) -> set[tuple]:
    async with factory() as session:
        result = await session.execute(
            select(
                TechEvent.id, TechEvent.title, TechEvent.summary,
                TechEvent.merged_into_id, TechEvent.updated_at,
            ).where(TechEvent.id.in_(ids))
        )
        return {tuple(row) for row in result.all()}


async def test_judge_relations_end_to_end_saves_and_leaves_events_and_documents_unchanged(
    session_factory,
):
    ids = await _seed(session_factory)
    documents = await _documents(session_factory, ids)
    events = await _events(session_factory, ids)
    client = _Client()

    report = await judge_relations(
        session_factory, config=settings.user.event_detection, client=client
    )

    assert report.failure is None
    (row,) = await _rows(session_factory, ids)
    assert (row.from_event_id, row.to_event_id) == (ids[0], ids[1])
    assert (row.verdict, row.reasoning) == (RelationVerdict.FOLLOWS, "이어진 전개다.")
    assert client.unloads == 1
    assert await _documents(session_factory, ids) == documents
    assert await _events(session_factory, ids) == events


async def test_load_verdict_keys_returns_direction_and_key(session_factory):
    first, second, third = await _seed(session_factory, 3)
    assert await _save(session_factory, first, second)
    assert await _save(session_factory, second, third)

    async with session_factory() as session:
        keys = await store.load_verdict_keys(session, [first, second])

    assert keys == {(first, second): ("m", "1", "a" * 64)}


async def _add_document(factory, event_id: uuid.UUID) -> None:
    async with factory() as session:
        vector = [0.0] * 768
        vector[0], vector[1] = 0.6, 0.8
        item = TechItem(
            id=uuid.uuid4(),
            title="ARG-342 relation item added",
            source_url=f"{_URL_PREFIX}added",
            raw_content="body",
            category=CategoryType.ALPHA,
            embedding=vector,
        )
        session.add(item)
        await session.flush()
        session.add(EventDocument(event_id=event_id, tech_item_id=item.id))
        await session.commit()


async def _judge(factory, client):
    return await judge_relations(
        factory, config=settings.user.event_detection, client=client
    )


async def test_rerun_end_to_end_keeps_one_row_and_asks_nothing(session_factory):
    ids = await _seed(session_factory, 3)  # 첫 사건 → 나머지 둘, 두 쌍
    await _judge(session_factory, _Client())
    before = {r.to_event_id: (r.id, r.input_sha) for r in await _rows(session_factory, ids)}
    assert set(before) == set(ids[1:])

    client = _Client()
    report = await _judge(session_factory, client)

    assert (client.queries, report.asked) == (0, 0)
    assert report.reused >= 2

    await _add_document(session_factory, ids[2])
    client = _Client()
    await _judge(session_factory, client)

    assert client.queries == 1
    rows = await _rows(session_factory, ids)
    assert len(rows) == 2
    after = {r.to_event_id: (r.id, r.input_sha) for r in rows}
    assert after[ids[1]] == before[ids[1]]
    assert after[ids[2]][0] == before[ids[2]][0]
    assert after[ids[2]][1] != before[ids[2]][1]


async def test_summary_rewrite_alone_does_not_reask(session_factory):
    ids = await _seed(session_factory)
    await _judge(session_factory, _Client())
    async with session_factory() as session:
        event = await session.get(TechEvent, ids[1])
        event.title, event.summary = "ARG-342 relation rewritten", "new summary"
        await session.commit()
    client = _Client()

    await _judge(session_factory, client)

    assert client.queries == 0


def test_correct_events_judges_in_a_second_event_loop(monkeypatch, capsys):
    """훅을 바꾸지 않은 실제 경로: 첫 루프가 DB를 쓴 뒤 두 번째 루프에서 판정한다."""
    from sqlalchemy import text

    import argos.cli as cli_module
    from argos.brain import llm_client
    from argos.brain.event_correction import CorrectionResult
    from argos.brain.recluster_candidates import ReclusterCandidates

    engine = create_async_engine(_DB_URL, poolclass=NullPool)
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    async def _recluster(session, *, start, end):
        await session.execute(text("SELECT 1"))  # 앱 풀에 연결을 남긴다
        return ReclusterCandidates(merges=(), splits=())

    async def _apply(candidates):
        return CorrectionResult()

    client = _Client()
    monkeypatch.setattr(cli_module, "_recluster_period_for_cli", _recluster)
    monkeypatch.setattr(cli_module, "_apply_corrections_for_cli", _apply)
    monkeypatch.setattr(llm_client, "get_llm_client", lambda: client)
    monkeypatch.setattr(settings.user.event_detection, "relation_judge_enabled", True)
    try:
        ids = asyncio.run(_seed(factory))
        args = ["correct-events", "--from", "2031-01-01", "--to", "2031-01-10"]
        for _ in range(2):  # 같은 프로세스에서 반복해도 풀이 옛 루프를 물지 않는다
            assert cli_module.main(args) == 0
        out = capsys.readouterr().out
        assert "이어진 사건 판정: 후보" in out
        assert "실패" not in out
        assert len(asyncio.run(_rows(factory, ids))) == 1
    finally:
        asyncio.run(_cleanup(factory))
        asyncio.run(engine.dispose())
