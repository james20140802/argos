"""별칭 층의 DB 읽기·쓰기 — ARG-312.

판정은 ``entity_aliases``(순수 함수)가 맡고, 여기서는 (1) 저장된 이름·문서 빈도·
본문을 읽어 입력을 만들고, (2) 계산된 계획을 ``entity_aliases`` 테이블에 반영한다.

``entities``·``document_entities``는 **읽기만** 한다. 이름 저장 경로
(``entity_store``)는 건드리지 않는다 — 사건 묶기가 읽는 입력이 그대로여야 한다.
ARG-313의 하루 배치가 같은 ``plan_aliases`` / ``apply_aliases``를 불러 쓸 수 있다.
"""

from __future__ import annotations

import uuid
from dataclasses import replace

from sqlalchemy import delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from argos.brain.entity_aliases import (
    AliasInputs,
    AliasLink,
    AliasPlan,
    EntityRow,
    ExistingAlias,
    compute_alias_plan,
)
from argos.brain.entity_store import name_document_frequency
from argos.config import settings
from argos.models.entity import Entity
from argos.models.entity_alias import AliasRule, EntityAlias
from argos.models.entity_pair_block import EntityPairBlock, PairBlockKind
from argos.models.not_technology_pin import NotTechnologyPin
from argos.models.role_assignment import AssignmentSource, RoleAssignment
from argos.models.tech_item import TechItem

_INSERT_CHUNK = 1000


class AliasTableMissing(RuntimeError):
    """``entity_aliases``가 아직 없다 — ``alembic upgrade head``가 먼저다."""


async def alias_table_exists(session: AsyncSession) -> bool:
    return (
        await session.scalar(text("SELECT to_regclass('public.entity_aliases') IS NOT NULL"))
    ) is True


async def blocked_alias_pairs(session: AsyncSession) -> frozenset[frozenset[uuid.UUID]]:
    """사람이 "같은 기술이 아니다"로 끊은 쌍 (ARG-349).

    마이그레이션(ARG-345) 전 DB에는 표가 없다 — 끊은 쌍 없음으로 본다.
    """
    exists = await session.scalar(
        text("SELECT to_regclass('public.entity_pair_blocks') IS NOT NULL")
    )
    if exists is not True:
        return frozenset()
    rows = (
        await session.execute(
            select(EntityPairBlock.low_entity_id, EntityPairBlock.high_entity_id).where(
                EntityPairBlock.kind == PairBlockKind.NOT_ALIAS
            )
        )
    ).all()
    return frozenset(frozenset((low, high)) for low, high in rows)


async def manual_assigned_ids(session: AsyncSession) -> frozenset[uuid.UUID]:
    """배정을 사람이 고친 이름 (ARG-317). 배정 표가 없는 옛 DB면 없음."""
    exists = await session.scalar(text("SELECT to_regclass('public.role_assignments') IS NOT NULL"))
    if exists is not True:
        return frozenset()
    return frozenset(
        await session.scalars(
            select(RoleAssignment.entity_id).where(RoleAssignment.source == AssignmentSource.MANUAL)
        )
    )


async def pinned_ids(session: AsyncSession) -> frozenset[uuid.UUID]:
    """사람이 "기술 아님"으로 고정한 이름 그대로 (ARG-348). 표가 없는 옛 DB면 없음."""
    exists = await session.scalar(
        text("SELECT to_regclass('public.not_technology_pins') IS NOT NULL")
    )
    if exists is not True:
        return frozenset()
    return frozenset(await session.scalars(select(NotTechnologyPin.entity_id)))


async def load_inputs(session: AsyncSession) -> AliasInputs:
    """읽기 전용. 테이블이 아직 없으면 기존 별칭은 비어 있는 것으로 본다."""
    rows = (await session.execute(select(Entity.id, Entity.normalized_key, Entity.name))).all()
    entities = tuple(EntityRow(id=r[0], key=r[1], name=r[2]) for r in rows)

    frequency, _ = await name_document_frequency(session)

    text_rows = (await session.execute(select(TechItem.title, TechItem.raw_content))).all()
    texts = tuple(f"{title or ''}\n{raw or ''}" for title, raw in text_rows)

    existing: tuple[ExistingAlias, ...] = ()
    if await alias_table_exists(session):
        found = (
            await session.execute(
                select(
                    EntityAlias.alias_entity_id,
                    EntityAlias.canonical_entity_id,
                    EntityAlias.rule,
                )
            )
        ).all()
        existing = tuple(ExistingAlias(r[0], r[1], AliasRule(r[2])) for r in found)

    return AliasInputs(
        entities=entities,
        doc_counts=frequency,
        texts=texts,
        existing=existing,
        blocked=await blocked_alias_pairs(session),
        manual_assigned=await manual_assigned_ids(session),
        pinned=await pinned_ids(session),
    )


async def plan_aliases(session: AsyncSession) -> AliasPlan:
    """별칭 계획을 만든다. SELECT만 실행한다."""
    return compute_alias_plan(await load_inputs(session), settings.user.aliases)


async def apply_aliases(session: AsyncSession, plan: AliasPlan) -> int:
    """계획대로 ``Manual``이 아닌 별칭 행을 교체한다. 커밋은 호출자 몫이다.

    지울 행을 먼저 지우고 넣는다 — 대표 이름이 바뀐 별칭은 같은 트랜잭션 안에서
    (지움, 넣음) 한 쌍이 되는데, ``alias_entity_id`` UNIQUE 때문에 순서가 거꾸로면 걸린다.
    """
    if not plan.changed:
        return 0
    if not await alias_table_exists(session):
        raise AliasTableMissing(
            "entity_aliases 테이블이 없습니다. `uv run alembic upgrade head`를 먼저 실행하세요."
        )

    # 신고와 같은 잠금(이름 행, id 순)을 지우기 전에 쥔다 — 교착을 막고, 아래에서
    # 읽은 상태가 커밋까지 그대로다.
    ids = {i for link in (*plan.added, *plan.removed) for i in (link.alias_id, link.canonical_id)}
    await session.execute(
        select(Entity.id)
        .where(Entity.id.in_(list(ids)))
        .order_by(Entity.id)
        .with_for_update(key_share=True)
    )

    plan = await _without_newly_reported(session, plan)
    removed_ids: list[uuid.UUID] = [link.alias_id for link in plan.removed]
    if removed_ids:
        await session.execute(
            delete(EntityAlias).where(
                EntityAlias.alias_entity_id.in_(removed_ids),
                EntityAlias.rule != AliasRule.MANUAL,
            )
        )
    added = await _without_blocked(session, plan.added)
    values = [
        {
            "id": uuid.uuid4(),
            "alias_entity_id": link.alias_id,
            "canonical_entity_id": link.canonical_id,
            "rule": link.rule,
            "evidence": dict(link.evidence),
        }
        for link in added
    ]
    for start in range(0, len(values), _INSERT_CHUNK):
        await session.execute(pg_insert(EntityAlias).values(values[start : start + _INSERT_CHUNK]))
    return len(added) + len(plan.removed)


async def _without_newly_reported(session: AsyncSession, plan: AliasPlan) -> AliasPlan:
    """계획을 세운 뒤 신고된 이름을 별칭으로 내리는 묶음의 변경을 통째로 뺀다.

    대표가 바뀌면 방금 고친 분류나 "기술 아님"이 가려진다. 옛 연결을 지우기 전에
    걸러 그 묶음은 지금 그대로 두고, 다음 실행이 신고를 반영해 다시 계산한다.
    """
    reported = (await manual_assigned_ids(session) | await pinned_ids(session)) - plan.decided
    stale = {link.alias_id for link in plan.added} & reported
    if not stale:
        return plan
    links = (*plan.added, *plan.removed)
    grown = True
    while grown:  # 이름을 나눠 가진 변경을 끝까지 따라간다
        ends = {i for link in links for i in (link.alias_id, link.canonical_id)
                if link.alias_id in stale or link.canonical_id in stale}
        grown = not ends <= stale
        stale |= ends
    return replace(
        plan,
        added=tuple(link for link in plan.added if link.alias_id not in stale),
        removed=tuple(link for link in plan.removed if link.alias_id not in stale),
    )


async def _without_blocked(
    session: AsyncSession, links: tuple[AliasLink, ...]
) -> list[AliasLink]:
    """계획을 세운 뒤의 변화를 쓰기 직전에 한 번 더 거른다. 잠금은 호출자가 쥐고 있다.

    그 사이 별칭 행이 생긴 이름(떼기를 되돌림)은 넣지 않고(``alias_entity_id`` UNIQUE),
    대표로도 쓰지 않는다. 그 사이 대표가 된 이름도 별칭으로 넣지 않는다 — 읽는 쪽은
    한 단계만 따라가므로 별칭의 별칭이 생기면 안 된다. 다음 실행이 다시 계산한다.
    뗀 이름이 끊은 상대의 묶음에 다시 붙지 않게 한다.
    """
    if not links:
        return []
    alias_ids = {link.alias_id for link in links}
    ends = list(alias_ids | {link.canonical_id for link in links})
    taken = set(
        await session.scalars(
            select(EntityAlias.alias_entity_id).where(EntityAlias.alias_entity_id.in_(ends))
        )
    )
    heads = set(
        await session.scalars(
            select(EntityAlias.canonical_entity_id).where(
                EntityAlias.canonical_entity_id.in_(list(alias_ids))
            )
        )
    )
    links = tuple(
        link
        for link in links
        if link.alias_id not in taken | heads and link.canonical_id not in taken
    )
    blocked = await blocked_alias_pairs(session)
    if not blocked:
        return list(links)

    members: dict[uuid.UUID, set[uuid.UUID]] = {
        link.canonical_id: {link.canonical_id} for link in links
    }
    for alias_id, canonical_id in (
        await session.execute(
            select(EntityAlias.alias_entity_id, EntityAlias.canonical_entity_id).where(
                EntityAlias.canonical_entity_id.in_(list(members))
            )
        )
    ).all():
        members[canonical_id].add(alias_id)

    kept: list[AliasLink] = []
    for link in links:
        group = members[link.canonical_id]
        if any(frozenset((link.alias_id, other)) in blocked for other in group):
            continue
        group.add(link.alias_id)
        kept.append(link)
    return kept
