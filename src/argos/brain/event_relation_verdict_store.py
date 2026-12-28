"""이어진 사건 판정이 읽고 쓰는 DB 경로 — ARG-342.

후보를 고르는 읽기는 ``event_relation_store``가 맡고, 여기는 고른 쌍을 물을 때
필요한 글·소속 문서를 읽고 판정 한 줄을 쓴다. commit은 호출자가 한다.
"""
from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import timezone
from typing import Iterable, Sequence

from sqlalchemy import any_, delete, func, literal, or_, select, text
from sqlalchemy.dialects.postgresql import ARRAY, UUID, insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from argos.models.event_document import EventDocument
from argos.models.event_relation import EventRelation, RelationVerdict
from argos.models.tech_event import TechEvent


VerdictKey = tuple[str, str, str]  # (model, prompt_version, input_sha)


@dataclass(frozen=True)
class EventText:
    title: str
    summary: str
    occurred_on: str  # YYYY-MM-DD


def _among(column, ids: Iterable[uuid.UUID]):
    """``column = ANY(:ids)``. 사건 전체를 넘겨도 바인드가 하나다(``IN``은 32,767개까지)."""
    return column == any_(literal(list(ids), ARRAY(UUID(as_uuid=True))))


async def relation_table_exists(session: AsyncSession) -> bool:
    """마이그레이션을 아직 안 올린 DB에서도 교정이 돌게 표를 먼저 확인한다."""
    return (
        await session.scalar(
            text("SELECT to_regclass('public.event_relations') IS NOT NULL")
        )
    ) is True


async def load_event_texts(
    session: AsyncSession, event_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, EventText]:
    """제목·요약이 둘 다 있고 이름이 낡지 않은(``naming_stale=False``) 살아 있는 사건만.

    막 갈라져 이름이 없는 사건을 빈 글로 물으면 근거 없는 판정이 저장된다. 가르고
    남은 사건은 옛 제목·요약을 ``naming_stale``인 채 들고 있어 이제 없는 기사로 묻게
    되고, 나중에 이름이 바뀌어도 ``input_sha``(문서 목록)로는 알 수 없다. 둘 다 빠진
    사건은 "이름 대기"로 센다.
    """
    rows = await session.execute(
        select(
            TechEvent.id, TechEvent.title, TechEvent.summary, TechEvent.occurred_at
        ).where(
            _among(TechEvent.id, event_ids),
            TechEvent.merged_into_id.is_(None),
            TechEvent.naming_stale.is_(False),
        )
    )
    return {
        row.id: EventText(
            title=row.title,
            summary=row.summary,
            occurred_on=row.occurred_at.astimezone(timezone.utc).date().isoformat(),
        )
        for row in rows
        if (row.title or "").strip() and (row.summary or "").strip()
    }


async def load_member_ids(
    session: AsyncSession, event_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, tuple[uuid.UUID, ...]]:
    ids = list(event_ids)
    members: dict[uuid.UUID, list[uuid.UUID]] = {event_id: [] for event_id in ids}
    rows = await session.execute(
        select(EventDocument.event_id, EventDocument.tech_item_id).where(
            _among(EventDocument.event_id, ids)
        )
    )
    for event_id, item_id in rows:
        members[event_id].append(item_id)
    return {event_id: tuple(sorted(items)) for event_id, items in members.items()}


async def load_verdict_keys(
    session: AsyncSession, event_ids: Iterable[uuid.UUID]
) -> dict[tuple[uuid.UUID, uuid.UUID], VerdictKey]:
    """저장된 판정의 ``(from, to)`` → 키. 양끝이 모두 ``event_ids``에 든 줄만."""
    ids = list(event_ids)
    rows = await session.execute(
        select(
            EventRelation.from_event_id,
            EventRelation.to_event_id,
            EventRelation.model,
            EventRelation.prompt_version,
            EventRelation.input_sha,
        ).where(
            _among(EventRelation.from_event_id, ids),
            _among(EventRelation.to_event_id, ids),
        )
    )
    return {
        (row.from_event_id, row.to_event_id): (
            row.model,
            row.prompt_version,
            row.input_sha,
        )
        for row in rows
    }


def members_sha(earlier: Sequence[uuid.UUID], later: Sequence[uuid.UUID]) -> str:
    """두 사건 소속 문서 목록의 해시. 사건 안 순서는 무관하고 앞/뒤는 구분한다."""
    joined = "|".join(
        ",".join(sorted(str(item_id) for item_id in side)) for side in (earlier, later)
    )
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


async def save_verdict(
    session: AsyncSession,
    *,
    from_id: uuid.UUID,
    to_id: uuid.UUID,
    verdict: RelationVerdict,
    reasoning: str,
    model: str,
    prompt_version: str,
    input_sha: str,
) -> bool:
    """이른 사건 → 늦은 사건 판정 한 줄을 쓴다. 쓸 수 없는 상태면 False.

    모델에 묻는 동안 사건이 바뀔 수 있으므로 같은 트랜잭션에서 다시 읽는다.
    순환을 막는 순서 규칙은 DB 제약이 아니라 여기가 지킨다.

    합침으로 사건 시각이 옮겨져(살아남은 사건 포함) 더는 후보가 아니게 된 쌍의 줄은
    여기서 손대지 않는다 — 교정 뒤 ``delete_changed_relations``가 지운다(그때 정리가
    실패했어도 방향이 뒤집힌 줄은 다음 실행에서 지워진다).
    """
    rows = await session.execute(
        select(TechEvent.id, TechEvent.occurred_at).where(
            TechEvent.id.in_([from_id, to_id]), TechEvent.merged_into_id.is_(None)
        )
    )
    occurred = {row.id: row.occurred_at for row in rows}
    if from_id not in occurred or to_id not in occurred:
        return False
    if not occurred[from_id] < occurred[to_id]:
        return False

    # 시각이 뒤집힌 적이 있으면 반대 방향 줄이 남아 있을 수 있다.
    await session.execute(
        delete(EventRelation).where(
            EventRelation.from_event_id == to_id, EventRelation.to_event_id == from_id
        )
    )
    values = {
        "verdict": verdict,
        "reasoning": reasoning,
        "model": model,
        "prompt_version": prompt_version,
        "input_sha": input_sha,
    }
    await session.execute(
        insert(EventRelation)
        .values(from_event_id=from_id, to_event_id=to_id, **values)
        .on_conflict_do_update(
            constraint="uq_event_relations_from_to",
            set_={**values, "updated_at": func.now()},
        )
    )
    return True


async def delete_changed_relations(
    session: AsyncSession, changed_event_ids: Iterable[uuid.UUID]
) -> int:
    """합쳐지거나 갈라진 사건이 낀 줄을 지우고 지운 줄 수를 돌려준다.

    ``changed_event_ids``에 더해, 지금 툼스톤인 사건이 낀 줄과 ``from``이 ``to``보다
    이르지 않은 줄도 지운다. 지난 실행에서 정리가 돌지 못했어도 여기서 지워진다 —
    기존 사건의 ``occurred_at``은 합침·가름만 옮기는데, 뒤집힌 줄이 남으면 순환이
    저장될 수 있다.
    """
    changed = list(changed_event_ids)
    tombstones = select(TechEvent.id).where(TechEvent.merged_into_id.is_not(None))
    earlier, later = aliased(TechEvent), aliased(TechEvent)
    not_forward = (
        select(earlier.id)
        .where(
            earlier.id == EventRelation.from_event_id,
            later.id == EventRelation.to_event_id,
            earlier.occurred_at >= later.occurred_at,
        )
        .correlate(EventRelation)
        .exists()
    )
    result = await session.execute(
        delete(EventRelation)
        .where(
            or_(
                EventRelation.from_event_id.in_(changed),
                EventRelation.to_event_id.in_(changed),
                EventRelation.from_event_id.in_(tombstones),
                EventRelation.to_event_id.in_(tombstones),
                not_forward,
            )
        )
        .execution_options(synchronize_session=False)
    )
    return result.rowcount
