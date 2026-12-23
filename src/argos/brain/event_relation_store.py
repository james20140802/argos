"""이어진 사건 후보의 입력을 DB에서 읽어 조립한다 — ARG-341.

SELECT만 실행한다. 이름은 **문서의 이름**(``document_entities``)에서 모으고,
별칭 층(``entity_aliases``)이 있으면 대표로 접은 뒤 코퍼스 전반에 흔한 이름을
뺀다. 흔한지는 저장 키의 문서 수와, 표기를 합친 대표의 문서 수 둘 다로 본다 —
표기별로는 문턱 아래여도 합치면 넘는 이름이 있다. 중심 임베딩은 소속 문서 임베딩으로 만든다. 선별 규칙은
``event_relation_candidates``가 맡는다.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Iterable, Sequence

from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from argos.brain.alias_store import alias_table_exists
from argos.brain.entity_frequency import common_names
from argos.brain.entity_store import common_name_keys
from argos.brain.event_relation_candidates import EventFeatures, centroid
from argos.config import settings
from argos.models.document_entity import DocumentEntity
from argos.models.entity import Entity
from argos.models.entity_alias import EntityAlias
from argos.models.event_document import EventDocument
from argos.models.tech_event import TechEvent
from argos.models.tech_item import TechItem


def _join_canonical(query: Select, canonical, *, with_aliases: bool) -> Select:
    """``document_entities``에서 시작한 쿼리에 대표 엔티티를 잇는다.

    별칭 행이 없는 엔티티(와 별칭 표가 없는 DB)는 자기 자신이 대표다.
    """
    canonical_id = DocumentEntity.entity_id
    if with_aliases:
        canonical_id = func.coalesce(
            EntityAlias.canonical_entity_id, DocumentEntity.entity_id
        )
        query = query.outerjoin(
            EntityAlias, EntityAlias.alias_entity_id == DocumentEntity.entity_id
        )
    return query.join(canonical, canonical.id == canonical_id)


def _name_rows_query(*, with_aliases: bool) -> Select:
    """(사건 id, 저장된 정규형 키, 대표 정규형 키). 툼스톤 사건은 뺀다."""
    canonical = aliased(Entity)
    query = (
        select(EventDocument.event_id, Entity.normalized_key, canonical.normalized_key)
        .select_from(EventDocument)
        .join(TechEvent, TechEvent.id == EventDocument.event_id)
        .join(DocumentEntity, DocumentEntity.tech_item_id == EventDocument.tech_item_id)
        .join(Entity, Entity.id == DocumentEntity.entity_id)
        .where(TechEvent.merged_into_id.is_(None))
    )
    return _join_canonical(query, canonical, with_aliases=with_aliases)


async def _folded_common_keys(session: AsyncSession) -> frozenset[str]:
    """표기를 합친 문서 수로 흔한 대표 키. 두 표기를 다 가진 문서는 한 번만 센다.

    규칙·문턱·분모(이름 있는 문서 수)는 ``common_name_keys``와 같다. 낮·밤 배정이
    쓰는 그 함수는 건드리지 않고 이 보고에서만 합산한다.
    """
    canonical = aliased(Entity)
    query = select(
        canonical.normalized_key,
        func.count(func.distinct(DocumentEntity.tech_item_id)),
    ).select_from(DocumentEntity)
    rows = await session.execute(
        _join_canonical(query, canonical, with_aliases=True).group_by(
            canonical.normalized_key
        )
    )
    frequency = {key: count for key, count in rows.all()}
    named = await session.scalar(
        select(func.count(func.distinct(DocumentEntity.tech_item_id)))
    )
    config = settings.user.event_detection
    return common_names(
        document_frequency=frequency,
        named_documents=int(named or 0),
        max_ratio=config.entity_common_doc_ratio,
        min_documents=config.entity_common_min_documents,
    )


async def load_event_features(session: AsyncSession) -> list[EventFeatures]:
    """살아 있는 사건 전부. 이름·중심이 없는 사건도 담는다(셈에 쓴다)."""
    event_rows = (
        await session.execute(
            select(TechEvent.id, TechEvent.title, TechEvent.occurred_at)
            .where(TechEvent.merged_into_id.is_(None))
            .order_by(TechEvent.occurred_at, TechEvent.id)
        )
    ).all()
    with_aliases = await alias_table_exists(session)
    name_rows = (
        await session.execute(_name_rows_query(with_aliases=with_aliases))
    ).all()
    # 문서 순서를 고정한다 — 평균을 내는 순서가 바뀌면 유사도 끝자리가 흔들린다.
    embedding_rows = (
        await session.execute(
            select(EventDocument.event_id, TechItem.embedding)
            .join(TechItem, TechItem.id == EventDocument.tech_item_id)
            .join(TechEvent, TechEvent.id == EventDocument.event_id)
            .where(
                TechEvent.merged_into_id.is_(None), TechItem.embedding.is_not(None)
            )
            .order_by(EventDocument.event_id, EventDocument.tech_item_id)
        )
    ).all()
    common = await common_name_keys(session)
    if with_aliases:  # 별칭 표가 없으면 합산 수가 저장 키의 수와 같다.
        common |= await _folded_common_keys(session)
    return assemble_features(event_rows, name_rows, embedding_rows, common=common)


def assemble_features(
    event_rows: Iterable[tuple[uuid.UUID, str | None, datetime]],
    name_rows: Iterable[tuple[uuid.UUID, str, str]],
    embedding_rows: Iterable[tuple[uuid.UUID, Sequence[float] | None]],
    *,
    common: frozenset[str],
) -> list[EventFeatures]:
    """읽은 행을 사건 특징으로 묶는다. ``event_rows``에 없는 사건의 행은 버린다.

    ``common``은 흔한 저장 키와 (표기를 합쳐 세면) 흔한 대표 키를 모은 집합이다.
    저장된 키나 대표 키 어느 쪽이든 여기 들면 그 언급은 버린다.
    """
    events = list(event_rows)
    names: dict[uuid.UUID, set[str]] = {row[0]: set() for row in events}
    embeddings: dict[uuid.UUID, list[Sequence[float] | None]] = {
        row[0]: [] for row in events
    }
    for event_id, stored_key, canonical_key in name_rows:
        if event_id not in names or stored_key in common or canonical_key in common:
            continue
        names[event_id].add(canonical_key)
    for event_id, embedding in embedding_rows:
        if event_id in embeddings:
            embeddings[event_id].append(embedding)

    return [
        EventFeatures(
            event_id=event_id,
            title=title,
            occurred_at=(
                occurred_at.replace(tzinfo=timezone.utc)
                if occurred_at.tzinfo is None
                else occurred_at
            ),
            names=frozenset(names[event_id]),
            centroid=centroid(embeddings[event_id]),
        )
        for event_id, title, occurred_at in events
    ]
