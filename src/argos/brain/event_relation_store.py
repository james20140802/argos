"""이어진 사건 후보의 입력을 DB에서 읽어 조립한다 — ARG-341.

SELECT만 실행한다. 이름은 **문서의 이름**(``document_entities``)에서 모으고,
별칭 층(``entity_aliases``)이 있으면 대표로 접은 뒤 코퍼스 전반에 흔한 이름을
뺀다. 중심 임베딩은 소속 문서 임베딩으로 만든다. 선별 규칙은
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
from argos.brain.entity_store import common_name_keys
from argos.brain.event_relation_candidates import EventFeatures, centroid
from argos.models.document_entity import DocumentEntity
from argos.models.entity import Entity
from argos.models.entity_alias import EntityAlias
from argos.models.event_document import EventDocument
from argos.models.tech_event import TechEvent
from argos.models.tech_item import TechItem


def _name_rows_query(*, with_aliases: bool) -> Select:
    """(사건 id, 저장된 정규형 키, 대표 정규형 키). 툼스톤 사건은 뺀다."""
    canonical = aliased(Entity)
    canonical_id = DocumentEntity.entity_id
    if with_aliases:
        canonical_id = func.coalesce(
            EntityAlias.canonical_entity_id, DocumentEntity.entity_id
        )
    query = (
        select(EventDocument.event_id, Entity.normalized_key, canonical.normalized_key)
        .select_from(EventDocument)
        .join(TechEvent, TechEvent.id == EventDocument.event_id)
        .join(DocumentEntity, DocumentEntity.tech_item_id == EventDocument.tech_item_id)
        .join(Entity, Entity.id == DocumentEntity.entity_id)
    )
    if with_aliases:
        query = query.outerjoin(
            EntityAlias, EntityAlias.alias_entity_id == DocumentEntity.entity_id
        )
    return query.join(canonical, canonical.id == canonical_id).where(
        TechEvent.merged_into_id.is_(None)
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
    return assemble_features(
        event_rows,
        name_rows,
        embedding_rows,
        common=await common_name_keys(session),
    )


def assemble_features(
    event_rows: Iterable[tuple[uuid.UUID, str | None, datetime]],
    name_rows: Iterable[tuple[uuid.UUID, str, str]],
    embedding_rows: Iterable[tuple[uuid.UUID, Sequence[float] | None]],
    *,
    common: frozenset[str],
) -> list[EventFeatures]:
    """읽은 행을 사건 특징으로 묶는다. ``event_rows``에 없는 사건의 행은 버린다.

    저장된 키나 대표 키 어느 쪽이든 흔한 이름이면 그 언급은 버린다.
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
