"""더보기 메뉴 신고의 쓰기와 되돌리기 (ARG-346, 상위 ARG-317).

신고 한 번 = 현재 상태를 바꾸는 쓰기 + ``classification_reports`` 한 행이고, 둘은 한
트랜잭션이다. 기록은 지우지 않으며 되돌리면 ``reverted_at``만 채운다. 뒤 신고 종류
(ARG-347~350)는 신고 함수를 더하고 ``_RESTORERS``에 복원 함수를 등록한다. 웹의
되돌리기 응답은 기본이 기술 페이지 다시 그리기라, 다른 화면에서 되돌리는 종류는 라우트에
응답을 따로 둔다.

갈래 확정본(``role_branches``)은 읽기만 한다. 배정 행은 ORM 객체로 읽지 않는다 — 웹
요청이 같은 세션으로 곧바로 페이지를 다시 그리므로, identity map에 옛 값이 남으면
신고 전 화면이 나온다.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Awaitable, Callable, Iterable

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from argos.models.classification_report import ClassificationReport, ReportKind
from argos.models.entity import Entity
from argos.models.entity_alias import AliasRule, EntityAlias
from argos.models.entity_pair_block import EntityPairBlock, PairBlockKind
from argos.models.not_technology_pin import NotTechnologyPin
from argos.models.role_assignment import AssignmentSource, RoleAssignment
from argos.models.role_branch import RoleBranch
from argos.models.tech_event import TechEvent
from argos.models.technology_profile import TechnologyProfile, TechVerdict
from argos.services.event_resolution import resolve_event

# role_assignments.unclassified_reason (String(40)) — 사람이 "해당 없음"을 골랐다.
REPORTED_NONE = "ReportedNone"
# technology_profiles.not_tech_reason (String(20)) — 사람이 "기술 아님"을 눌렀다.
REPORTED_NOT_TECH = "Reported"

# 되돌릴 수 있는 프로필 칸 전부(id·entity_id·생성 시각 제외).
_PROFILE_COLUMNS = (
    "verdict", "not_tech_reason", "kind", "description", "role_en",
    "described_doc_count", "described_at", "model",
)


class ReportError(Exception):
    """사용자에게 그대로 보일 한국어 한 줄."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


async def _lock_entities(
    session: AsyncSession, ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, Entity]:
    """같은 이름에 대한 신고·되돌리기를 줄 세운다(배정 행이 아직 없어도).

    여러 이름은 id 오름차순으로 잠가 교착을 막는다. ``FOR NO KEY UPDATE``라 이 이름을
    참조하는 다른 쓰기(FK)는 막지 않는다.
    """
    rows = await session.scalars(
        select(Entity)
        .where(Entity.id.in_(list(ids)))
        .order_by(Entity.id)
        .with_for_update(key_share=True)
    )
    return {e.id: e for e in rows}


async def _current_assignment(session: AsyncSession, entity_id: uuid.UUID):
    return (
        await session.execute(
            select(
                RoleAssignment.branch_id,
                RoleAssignment.source,
                RoleAssignment.unclassified_reason,
                RoleAssignment.evidence,
                RoleAssignment.assigned_at,
                RoleAssignment.run_id,
            )
            .where(RoleAssignment.entity_id == entity_id)
            .with_for_update()
        )
    ).one_or_none()


async def _branch_row(session: AsyncSession, branch_id: uuid.UUID | None):
    """(이름, 위 갈래 id). 없으면 ``None``."""
    if branch_id is None:
        return None
    return (
        await session.execute(
            select(RoleBranch.name, RoleBranch.parent_id).where(RoleBranch.id == branch_id)
        )
    ).one_or_none()


async def _upsert_assignment(
    session: AsyncSession, entity_id: uuid.UUID, values: dict[str, Any]
) -> None:
    stmt = pg_insert(RoleAssignment).values(id=uuid.uuid4(), entity_id=entity_id, **values)
    await session.execute(
        stmt.on_conflict_do_update(
            index_elements=[RoleAssignment.entity_id],
            set_={**values, "updated_at": func.now()},
        )
    )


async def _snapshot_profile(session: AsyncSession, entity_id: uuid.UUID) -> dict | None:
    """프로필의 모든 칸(JSON에 담을 수 있는 값). 행이 없으면 ``None``."""
    row = (
        await session.execute(
            select(*(getattr(TechnologyProfile, c) for c in _PROFILE_COLUMNS))
            .where(TechnologyProfile.entity_id == entity_id)
            .with_for_update()
        )
    ).one_or_none()
    if row is None:
        return None
    snap = dict(zip(_PROFILE_COLUMNS, row))
    snap["verdict"] = TechVerdict(snap["verdict"]).value
    if snap["described_at"] is not None:
        snap["described_at"] = snap["described_at"].isoformat()
    return snap


async def _restore_profile(
    session: AsyncSession, entity_id: uuid.UUID, snap: dict | None
) -> None:
    if snap is None:
        await session.execute(
            delete(TechnologyProfile).where(TechnologyProfile.entity_id == entity_id)
        )
        return
    values = {c: snap[c] for c in _PROFILE_COLUMNS}
    values["verdict"] = TechVerdict(values["verdict"])
    if values["described_at"] is not None:
        values["described_at"] = datetime.fromisoformat(values["described_at"])
    stmt = pg_insert(TechnologyProfile).values(id=uuid.uuid4(), entity_id=entity_id, **values)
    await session.execute(
        stmt.on_conflict_do_update(
            index_elements=[TechnologyProfile.entity_id],
            set_={**values, "updated_at": func.now()},
        )
    )


async def _snapshot_assignment(session: AsyncSession, entity_id: uuid.UUID) -> dict | None:
    """배정 행(JSON에 담을 수 있는 값, 갈래 이름 포함). 행이 없으면 ``None``."""
    current = await _current_assignment(session, entity_id)
    if current is None:
        return None
    branch = await _branch_row(session, current.branch_id)
    return {
        "branch_id": str(current.branch_id) if current.branch_id else None,
        "branch_name": branch.name if branch else None,
        "source": current.source.value,
        "unclassified_reason": current.unclassified_reason,
        "evidence": current.evidence,
        "assigned_at": current.assigned_at.isoformat(),
        "run_id": str(current.run_id) if current.run_id else None,
    }


async def _restore_assignment(
    session: AsyncSession, entity_id: uuid.UUID, snap: dict | None
) -> None:
    branch_id = uuid.UUID(snap["branch_id"]) if snap and snap["branch_id"] else None
    # 직전 갈래가 그 사이 지워졌으면 행을 없애 자동 배정 대상으로 돌린다.
    if snap is None or (branch_id is not None and await _branch_row(session, branch_id) is None):
        await session.execute(delete(RoleAssignment).where(RoleAssignment.entity_id == entity_id))
        return
    await _upsert_assignment(
        session,
        entity_id,
        dict(
            branch_id=branch_id,
            source=AssignmentSource(snap["source"]),
            unclassified_reason=snap["unclassified_reason"],
            evidence=snap["evidence"],
            assigned_at=datetime.fromisoformat(snap["assigned_at"]),
            run_id=uuid.UUID(snap["run_id"]) if snap["run_id"] else None,
        ),
    )


async def report_wrong_branch(
    session: AsyncSession, entity_id: uuid.UUID, branch_id: uuid.UUID | None
) -> uuid.UUID:
    """"분류가 틀렸어요" — 고른 아래 갈래(``None`` = "해당 없음")로 ``Manual`` 고정. 커밋한다."""
    entity = (await _lock_entities(session, [entity_id])).get(entity_id)
    is_alias = await session.scalar(
        select(EntityAlias.alias_entity_id).where(EntityAlias.alias_entity_id == entity_id)
    )
    verdict = await session.scalar(
        select(TechnologyProfile.verdict).where(TechnologyProfile.entity_id == entity_id)
    )
    if entity is None or is_alias is not None or verdict != TechVerdict.TECHNOLOGY:
        raise ReportError("이 기술은 신고할 수 없어요.")

    after: dict[str, Any] = {"branch_id": None, "branch_name": None, "parent_name": None}
    if branch_id is not None:
        branch = await _branch_row(session, branch_id)
        if branch is None or branch.parent_id is None:
            raise ReportError("고를 수 없는 갈래예요.")
        parent = await _branch_row(session, branch.parent_id)
        after = {
            "branch_id": str(branch_id),
            "branch_name": branch.name,
            "parent_name": parent.name if parent else None,
        }

    previous = await _snapshot_assignment(session, entity_id)
    before: dict[str, Any] = {"assignment": previous}
    # '기사에서 함께 나열됨'은 사실 증거라 남기고, 옛 갈래를 고른 이유는 버린다.
    neighbors: list = []
    if previous is not None and isinstance(previous["evidence"], dict):
        neighbors = previous["evidence"].get("neighbors") or []

    await _upsert_assignment(
        session,
        entity_id,
        dict(
            branch_id=branch_id,
            source=AssignmentSource.MANUAL,
            unclassified_reason=None if branch_id is not None else REPORTED_NONE,
            evidence={"neighbors": neighbors},
            assigned_at=func.now(),
            run_id=None,
        ),
    )
    report_id = uuid.uuid4()
    session.add(
        ClassificationReport(
            id=report_id,
            kind=ReportKind.WRONG_BRANCH,
            entity_id=entity_id,
            target_name=entity.name,
            before=before,
            after=after,
            # 트랜잭션 시작 시각(now())이 아니라 잠금을 얻은 뒤의 시각 — 먼저 시작해
            # 늦게 반영된 신고가 '옛 신고'로 보이지 않게 한다.
            reported_at=func.clock_timestamp(),
        )
    )
    await session.commit()
    return report_id


async def _restore_wrong_branch(session: AsyncSession, report: ClassificationReport) -> None:
    if report.entity_id is None:
        raise ReportError("이 기술이 더 이상 없어 되돌릴 수 없어요.")
    await _restore_assignment(session, report.entity_id, report.before.get("assignment"))


async def _open_not_similar_report(
    session: AsyncSession, entity_id: uuid.UUID, other_id: uuid.UUID
) -> uuid.UUID | None:
    """같은 순서 없는 쌍의 유효한 ``NotSimilar`` 신고. 저장된 id는 지금의 대표로 접어 본다."""
    first, second = aliased(EntityAlias), aliased(EntityAlias)
    stored = func.coalesce(first.canonical_entity_id, ClassificationReport.entity_id)
    stored_other = func.coalesce(
        second.canonical_entity_id, ClassificationReport.other_entity_id
    )
    return await session.scalar(
        select(ClassificationReport.id)
        .outerjoin(first, first.alias_entity_id == ClassificationReport.entity_id)
        .outerjoin(second, second.alias_entity_id == ClassificationReport.other_entity_id)
        .where(
            ClassificationReport.kind == ReportKind.NOT_SIMILAR,
            ClassificationReport.reverted_at.is_(None),
            or_(
                and_(stored == entity_id, stored_other == other_id),
                and_(stored == other_id, stored_other == entity_id),
            ),
        )
        .order_by(ClassificationReport.reported_at.desc())
        .limit(1)
    )


async def report_not_similar(
    session: AsyncSession, entity_id: uuid.UUID, other_id: uuid.UUID
) -> uuid.UUID:
    """"이건 비슷하지 않아요" — 두 기술의 쌍을 끊는다. 커밋한다.

    갈래는 바꾸지 않는다. 그 쌍의 유효한 신고가 이미 있으면 그 id를 돌려준다.
    """
    ids = [entity_id, other_id]
    entities = await _lock_entities(session, ids)
    technologies = await session.scalar(
        select(func.count())
        .select_from(TechnologyProfile)
        .where(
            TechnologyProfile.entity_id.in_(ids),
            TechnologyProfile.verdict == TechVerdict.TECHNOLOGY,
            TechnologyProfile.entity_id.not_in(select(EntityAlias.alias_entity_id)),
        )
    )
    # 같은 id 둘이면 1개, 별칭·비기술·없는 이름이 섞이면 2개가 안 된다.
    if len(entities) != 2 or technologies != 2:
        raise ReportError("이 기술은 신고할 수 없어요.")

    existing = await _open_not_similar_report(session, entity_id, other_id)
    if existing is not None:
        await session.commit()  # 잠금을 푼다
        return existing

    low, high = sorted(ids)
    await session.execute(
        pg_insert(EntityPairBlock)
        .values(
            id=uuid.uuid4(),
            kind=PairBlockKind.NOT_SIMILAR,
            low_entity_id=low,
            high_entity_id=high,
        )
        .on_conflict_do_nothing()
    )
    report_id = uuid.uuid4()
    session.add(
        ClassificationReport(
            id=report_id,
            kind=ReportKind.NOT_SIMILAR,
            entity_id=entity_id,
            other_entity_id=other_id,
            target_name=entities[entity_id].name,
            other_name=entities[other_id].name,
            before={"blocked": False},
            after={"blocked": True},
            reported_at=func.clock_timestamp(),
        )
    )
    await session.commit()
    return report_id


async def _restore_not_similar(session: AsyncSession, report: ClassificationReport) -> None:
    if report.entity_id is None or report.other_entity_id is None:
        raise ReportError("이 기술이 더 이상 없어 되돌릴 수 없어요.")
    low, high = sorted((report.entity_id, report.other_entity_id))
    await session.execute(
        delete(EntityPairBlock).where(
            EntityPairBlock.kind == PairBlockKind.NOT_SIMILAR,
            EntityPairBlock.low_entity_id == low,
            EntityPairBlock.high_entity_id == high,
        )
    )


async def report_not_technology(session: AsyncSession, entity_id: uuid.UUID) -> uuid.UUID:
    """"이건 기술이 아니에요" — 이름을 고정하고 판정을 바꾸고 배정을 없앤다. 커밋한다.

    이미 고정되어 유효한 신고가 있으면 그 id를 돌려준다.
    """
    entity = (await _lock_entities(session, [entity_id])).get(entity_id)
    is_alias = await session.scalar(
        select(EntityAlias.alias_entity_id).where(EntityAlias.alias_entity_id == entity_id)
    )
    profile = await _snapshot_profile(session, entity_id)
    if entity is None or is_alias is not None or profile is None:
        raise ReportError("이 기술은 신고할 수 없어요.")
    if profile["verdict"] != TechVerdict.TECHNOLOGY.value:
        existing = await session.scalar(
            select(ClassificationReport.id)
            .join(NotTechnologyPin, NotTechnologyPin.entity_id == ClassificationReport.entity_id)
            .where(
                ClassificationReport.entity_id == entity_id,
                ClassificationReport.kind == ReportKind.NOT_TECHNOLOGY,
                ClassificationReport.reverted_at.is_(None),
            )
            .order_by(ClassificationReport.reported_at.desc())
            .limit(1)
        )
        if existing is None:
            raise ReportError("이 기술은 신고할 수 없어요.")
        await session.commit()  # 잠금을 푼다
        return existing

    assignment = await _snapshot_assignment(session, entity_id)
    await session.execute(
        pg_insert(NotTechnologyPin)
        .values(id=uuid.uuid4(), entity_id=entity_id)
        .on_conflict_do_nothing()
    )
    await _restore_profile(
        session,
        entity_id,
        {**profile, "verdict": TechVerdict.NOT_TECHNOLOGY.value, "not_tech_reason": REPORTED_NOT_TECH},
    )
    await _restore_assignment(session, entity_id, None)
    report_id = uuid.uuid4()
    session.add(
        ClassificationReport(
            id=report_id,
            kind=ReportKind.NOT_TECHNOLOGY,
            entity_id=entity_id,
            target_name=entity.name,
            before={"profile": profile, "assignment": assignment},
            after={"verdict": TechVerdict.NOT_TECHNOLOGY.value},
            reported_at=func.clock_timestamp(),
        )
    )
    await session.commit()
    return report_id


async def _restore_not_technology(session: AsyncSession, report: ClassificationReport) -> None:
    if report.entity_id is None:
        raise ReportError("이 기술이 더 이상 없어 되돌릴 수 없어요.")
    await session.execute(
        delete(NotTechnologyPin).where(NotTechnologyPin.entity_id == report.entity_id)
    )
    await _restore_profile(session, report.entity_id, report.before.get("profile"))
    await _restore_assignment(session, report.entity_id, report.before.get("assignment"))


async def report_wrongly_merged(
    session: AsyncSession, entity_id: uuid.UUID, alias_id: uuid.UUID | None
) -> uuid.UUID:
    """"다른 기술이 하나로 합쳐졌어요" — 붙은 이름 하나를 떼어낸다. 커밋한다.

    붙은 이름이 없으면 ``alias_id=None``으로 기록만 한다. 떼어낸 이름의 설명·배정은
    지워 다음 밤 처리가 새 이름처럼 다루게 한다.
    """
    ids = [entity_id] if alias_id is None else [entity_id, alias_id]
    entities = await _lock_entities(session, ids)
    entity = entities.get(entity_id)
    is_alias = await session.scalar(
        select(EntityAlias.alias_entity_id).where(EntityAlias.alias_entity_id == entity_id)
    )
    verdict = await session.scalar(
        select(TechnologyProfile.verdict).where(TechnologyProfile.entity_id == entity_id)
    )
    if entity is None or is_alias is not None or verdict != TechVerdict.TECHNOLOGY:
        raise ReportError("이 기술은 신고할 수 없어요.")

    before: dict[str, Any] = {}
    after: dict[str, Any] = {}
    if alias_id is None:
        attached = await session.scalar(
            select(EntityAlias.alias_entity_id)
            .where(EntityAlias.canonical_entity_id == entity_id)
            .limit(1)
        )
        if attached is not None:
            raise ReportError("뗄 이름을 골라 주세요.")
        existing = await session.scalar(
            select(ClassificationReport.id)
            .where(
                ClassificationReport.entity_id == entity_id,
                ClassificationReport.kind == ReportKind.WRONGLY_MERGED,
                ClassificationReport.other_name.is_(None),
                ClassificationReport.reverted_at.is_(None),
            )
            .limit(1)
        )
        if existing is not None:
            await session.commit()  # 잠금을 푼다
            return existing
    else:
        link = (
            await session.execute(
                select(EntityAlias.rule, EntityAlias.evidence)
                .where(
                    EntityAlias.alias_entity_id == alias_id,
                    EntityAlias.canonical_entity_id == entity_id,
                )
                .with_for_update()
            )
        ).one_or_none()
        if link is None:
            raise ReportError("뗄 수 없는 이름이에요.")
        before = {
            "alias": {
                "canonical_id": str(entity_id),
                "rule": link.rule.value,
                "evidence": link.evidence,
            },
            "profile": await _snapshot_profile(session, alias_id),
            "assignment": await _snapshot_assignment(session, alias_id),
        }
        after = {"detached": True}
        await session.execute(
            delete(EntityAlias).where(EntityAlias.alias_entity_id == alias_id)
        )
        low, high = sorted((entity_id, alias_id))
        await session.execute(
            pg_insert(EntityPairBlock)
            .values(
                id=uuid.uuid4(),
                kind=PairBlockKind.NOT_ALIAS,
                low_entity_id=low,
                high_entity_id=high,
            )
            .on_conflict_do_nothing()
        )
        await _restore_profile(session, alias_id, None)
        await _restore_assignment(session, alias_id, None)

    report_id = uuid.uuid4()
    session.add(
        ClassificationReport(
            id=report_id,
            kind=ReportKind.WRONGLY_MERGED,
            entity_id=entity_id,
            other_entity_id=alias_id,
            target_name=entity.name,
            other_name=None if alias_id is None else entities[alias_id].name,
            before=before,
            after=after,
            reported_at=func.clock_timestamp(),
        )
    )
    await session.commit()
    return report_id


async def _restore_wrongly_merged(session: AsyncSession, report: ClassificationReport) -> None:
    link = report.before.get("alias")
    if link is None:  # 기록만 한 신고
        return
    canonical_id, alias_id = report.entity_id, report.other_entity_id
    if canonical_id is None or alias_id is None:
        raise ReportError("이 기술이 더 이상 없어 되돌릴 수 없어요.")
    changed = await session.scalar(
        select(EntityAlias.alias_entity_id)
        .where(
            or_(
                EntityAlias.alias_entity_id.in_([canonical_id, alias_id]),
                EntityAlias.canonical_entity_id == alias_id,
            )
        )
        .limit(1)
    )
    if changed is not None:
        raise ReportError("그 사이 이름 묶음이 바뀌어 되돌릴 수 없어요.")
    # 떼어낸 이름에 그 뒤 들어온 신고(분류·기술 아님)는 덮지 않는다.
    newer = await session.scalar(
        select(ClassificationReport.id)
        .where(
            ClassificationReport.entity_id == alias_id,
            ClassificationReport.kind.in_(_ASSIGNMENT_KINDS),
            ClassificationReport.reverted_at.is_(None),
            ClassificationReport.reported_at > report.reported_at,
        )
        .limit(1)
    )
    if newer is not None:
        raise ReportError("그 뒤에 다시 신고해서 되돌릴 수 없어요.")

    low, high = sorted((canonical_id, alias_id))
    await session.execute(
        delete(EntityPairBlock).where(
            EntityPairBlock.kind == PairBlockKind.NOT_ALIAS,
            EntityPairBlock.low_entity_id == low,
            EntityPairBlock.high_entity_id == high,
        )
    )
    await session.execute(
        pg_insert(EntityAlias).values(
            id=uuid.uuid4(),
            alias_entity_id=alias_id,
            canonical_entity_id=canonical_id,
            rule=AliasRule(link["rule"]),
            evidence=link["evidence"],
        )
    )
    await _restore_profile(session, alias_id, report.before.get("profile"))
    await _restore_assignment(session, alias_id, report.before.get("assignment"))


async def report_mixed_event(session: AsyncSession, event_id: uuid.UUID) -> uuid.UUID:
    """"이 사건에 다른 소식이 섞였어요" — 기록만 한다(사건은 그대로). 커밋한다.

    합쳐진 사건은 살아남은 사건에 남긴다. 그 사건의 유효한 신고가 있으면 그 id를 돌려준다.
    """
    survivor = await resolve_event(session, event_id)
    row = (
        await session.execute(select(TechEvent.title).where(TechEvent.id == survivor))
    ).one_or_none()
    if row is None:
        raise ReportError("이 사건을 찾을 수 없어요.")

    insert = (
        pg_insert(ClassificationReport)
        .values(
            id=uuid.uuid4(),
            kind=ReportKind.MIXED_EVENT,
            event_id=survivor,
            target_name=(row.title or "").strip() or "제목 없음",
            before={},
            after={},
            reported_at=func.clock_timestamp(),
        )
        # 유효한 신고는 사건당 하나(부분 UNIQUE) — 동시에 눌러도 오류가 나지 않는다.
        .on_conflict_do_nothing()
        .returning(ClassificationReport.id)
    )
    # 넣지 못했는데 조회 전에 그 신고가 되돌려졌으면 한 번 더 넣는다.
    for _ in range(2):
        report_id = await session.scalar(insert) or await session.scalar(
            select(ClassificationReport.id).where(
                ClassificationReport.event_id == survivor,
                ClassificationReport.kind == ReportKind.MIXED_EVENT,
                ClassificationReport.reverted_at.is_(None),
            )
        )
        if report_id is not None:
            await session.commit()
            return report_id
    raise ReportError("반영하지 못했어요. 잠시 뒤 다시 시도해 주세요.")


async def _restore_mixed_event(session: AsyncSession, report: ClassificationReport) -> None:
    """바꾼 상태가 없다 — ``reverted_at``만 채운다."""


Restorer = Callable[[AsyncSession, ClassificationReport], Awaitable[None]]

_RESTORERS: dict[ReportKind, Restorer] = {
    ReportKind.WRONG_BRANCH: _restore_wrong_branch,
    ReportKind.NOT_SIMILAR: _restore_not_similar,
    ReportKind.NOT_TECHNOLOGY: _restore_not_technology,
    ReportKind.WRONGLY_MERGED: _restore_wrongly_merged,
    ReportKind.MIXED_EVENT: _restore_mixed_event,
}

# 배정을 함께 바꾸는 종류들 — 되돌리기 순서를 서로 따진다.
_ASSIGNMENT_KINDS = (ReportKind.WRONG_BRANCH, ReportKind.NOT_TECHNOLOGY)


async def _has_newer_report(session: AsyncSession, report: ClassificationReport) -> bool:
    """같은 대상의 상태를 다시 바꾼, 되돌리지 않은 더 새로운 신고가 있나.

    같은 종류만 본다. 단 배정을 바꾸는 종류(``_ASSIGNMENT_KINDS``)는 서로도 본다.
    """
    targets = (
        (ClassificationReport.entity_id, report.entity_id),
        (ClassificationReport.other_entity_id, report.other_entity_id),
        (ClassificationReport.event_id, report.event_id),
    )
    # 대상이 모두 지워졌으면 '같은 대상'을 가릴 수 없다.
    if all(value is None for _col, value in targets):
        return False
    kinds = _ASSIGNMENT_KINDS if report.kind in _ASSIGNMENT_KINDS else (report.kind,)
    found = await session.scalar(
        select(ClassificationReport.id)
        .where(
            ClassificationReport.id != report.id,
            ClassificationReport.kind.in_(kinds),
            ClassificationReport.reverted_at.is_(None),
            *(col.is_not_distinct_from(value) for col, value in targets),
            or_(
                ClassificationReport.reported_at > report.reported_at,
                and_(
                    ClassificationReport.reported_at == report.reported_at,
                    ClassificationReport.created_at >= report.created_at,
                ),
            ),
        )
        .limit(1)
    )
    return found is not None


async def undo_report(session: AsyncSession, report_id: uuid.UUID) -> ClassificationReport:
    """신고 하나를 직전 상태로 되돌리고 '되돌림'으로 남긴다. 커밋한다."""
    report = await session.scalar(
        select(ClassificationReport)
        .where(ClassificationReport.id == report_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if report is None:
        raise ReportError("신고를 찾을 수 없어요.")
    if report.reverted_at is not None:
        raise ReportError("이미 되돌린 신고예요.")
    await _lock_entities(
        session, [i for i in (report.entity_id, report.other_entity_id) if i is not None]
    )
    if await _has_newer_report(session, report):
        raise ReportError("그 뒤에 다시 신고해서 되돌릴 수 없어요.")
    restore = _RESTORERS.get(report.kind)
    if restore is None:
        raise ReportError("이 신고는 되돌릴 수 없어요.")
    await restore(session, report)
    report.reverted_at = await session.scalar(select(func.clock_timestamp()))
    await session.commit()
    return report
