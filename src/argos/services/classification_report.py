"""더보기 메뉴 신고의 쓰기와 되돌리기 (ARG-346, 상위 ARG-317).

신고 한 번 = 현재 상태를 바꾸는 쓰기 + ``classification_reports`` 한 행이고, 둘은 한
트랜잭션이다. 기록은 지우지 않으며 되돌리면 ``reverted_at``만 채운다. 뒤 신고 종류
(ARG-347~350)는 신고 함수를 더하고 ``_RESTORERS``에 복원 함수를 등록한다. 웹의
되돌리기 응답은 지금 기술 페이지만 다시 그리므로, 다른 화면이 필요한 종류는 그 이슈가
다시 그리기를 함께 더해야 한다.

갈래 확정본(``role_branches``)은 읽기만 한다. 배정 행은 ORM 객체로 읽지 않는다 — 웹
요청이 같은 세션으로 곧바로 페이지를 다시 그리므로, identity map에 옛 값이 남으면
신고 전 화면이 나온다.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Awaitable, Callable

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from argos.models.classification_report import ClassificationReport, ReportKind
from argos.models.entity import Entity
from argos.models.entity_alias import EntityAlias
from argos.models.role_assignment import AssignmentSource, RoleAssignment
from argos.models.role_branch import RoleBranch
from argos.models.technology_profile import TechnologyProfile, TechVerdict

# role_assignments.unclassified_reason (String(40)) — 사람이 "해당 없음"을 골랐다.
REPORTED_NONE = "ReportedNone"


class ReportError(Exception):
    """사용자에게 그대로 보일 한국어 한 줄."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


async def _lock_entity(session: AsyncSession, entity_id: uuid.UUID) -> Entity | None:
    """같은 이름에 대한 신고·되돌리기를 줄 세운다(배정 행이 아직 없어도).

    ``FOR NO KEY UPDATE``라 이 이름을 참조하는 다른 쓰기(FK)는 막지 않는다.
    """
    return await session.scalar(
        select(Entity).where(Entity.id == entity_id).with_for_update(key_share=True)
    )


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


async def report_wrong_branch(
    session: AsyncSession, entity_id: uuid.UUID, branch_id: uuid.UUID | None
) -> uuid.UUID:
    """"분류가 틀렸어요" — 고른 아래 갈래(``None`` = "해당 없음")로 ``Manual`` 고정. 커밋한다."""
    entity = await _lock_entity(session, entity_id)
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

    current = await _current_assignment(session, entity_id)
    before: dict[str, Any] = {"assignment": None}
    neighbors: list = []
    if current is not None:
        old_branch = await _branch_row(session, current.branch_id)
        before["assignment"] = {
            "branch_id": str(current.branch_id) if current.branch_id else None,
            "branch_name": old_branch.name if old_branch else None,
            "source": current.source.value,
            "unclassified_reason": current.unclassified_reason,
            "evidence": current.evidence,
            "assigned_at": current.assigned_at.isoformat(),
            "run_id": str(current.run_id) if current.run_id else None,
        }
        # '기사에서 함께 나열됨'은 사실 증거라 남기고, 옛 갈래를 고른 이유는 버린다.
        if isinstance(current.evidence, dict):
            neighbors = current.evidence.get("neighbors") or []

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
    prev = report.before.get("assignment")
    branch_id = uuid.UUID(prev["branch_id"]) if prev and prev["branch_id"] else None
    # 직전 갈래가 그 사이 지워졌으면 행을 없애 자동 배정 대상으로 돌린다.
    if prev is None or (branch_id is not None and await _branch_row(session, branch_id) is None):
        await session.execute(
            delete(RoleAssignment).where(RoleAssignment.entity_id == report.entity_id)
        )
        return
    await _upsert_assignment(
        session,
        report.entity_id,
        dict(
            branch_id=branch_id,
            source=AssignmentSource(prev["source"]),
            unclassified_reason=prev["unclassified_reason"],
            evidence=prev["evidence"],
            assigned_at=datetime.fromisoformat(prev["assigned_at"]),
            run_id=uuid.UUID(prev["run_id"]) if prev["run_id"] else None,
        ),
    )


Restorer = Callable[[AsyncSession, ClassificationReport], Awaitable[None]]

_RESTORERS: dict[ReportKind, Restorer] = {
    ReportKind.WRONG_BRANCH: _restore_wrong_branch,
}


async def _has_newer_report(session: AsyncSession, report: ClassificationReport) -> bool:
    """같은 대상·같은 종류의 되돌리지 않은 더 새로운 신고가 있나."""
    targets = (
        (ClassificationReport.entity_id, report.entity_id),
        (ClassificationReport.other_entity_id, report.other_entity_id),
        (ClassificationReport.event_id, report.event_id),
    )
    # 대상이 모두 지워졌으면 '같은 대상'을 가릴 수 없다.
    if all(value is None for _col, value in targets):
        return False
    found = await session.scalar(
        select(ClassificationReport.id)
        .where(
            ClassificationReport.id != report.id,
            ClassificationReport.kind == report.kind,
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
    if report.entity_id is not None:
        await _lock_entity(session, report.entity_id)
    if await _has_newer_report(session, report):
        raise ReportError("그 뒤에 다시 신고해서 되돌릴 수 없어요.")
    restore = _RESTORERS.get(report.kind)
    if restore is None:
        raise ReportError("이 신고는 되돌릴 수 없어요.")
    await restore(session, report)
    report.reverted_at = await session.scalar(select(func.clock_timestamp()))
    await session.commit()
    return report
