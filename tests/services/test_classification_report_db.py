"""ARG-346: "분류가 틀렸어요" 신고·되돌리기 — DB 기반(없으면 self-skip)."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest

from argos.config import TaxonomyConfig, settings
from argos.models.role_assignment import AssignmentSource
from tests.conftest import db_reachable as _db_reachable

_DB_URL: str = settings.database_url

pytestmark = [
    pytest.mark.skipif(
        not _db_reachable(_DB_URL),
        reason="pgvector DB not reachable — skipping ARG-346 DB-backed tests",
    ),
    pytest.mark.asyncio,
]

ASSIGNED_AT = datetime(2026, 1, 2, 3, 4, 5, 6000, tzinfo=timezone.utc)
RUN_ID = uuid.UUID("aaaaaaaa-0000-0000-0000-000000000001")
NEIGHBORS = [{"name": "zzarg346 other", "count": 2, "examples": ["a, b"]}]
EVIDENCE = {"neighbors": NEIGHBORS, "llm_reason": "옛 이유"}


@asynccontextmanager
async def _seeded(*, assign: bool = True):
    """위 갈래 1 + 아래 갈래 3, 기술·별칭·비기술 이름. 끝나면 심은 행만 지운다."""
    from sqlalchemy import delete, or_
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    from argos.models.classification_report import ClassificationReport
    from argos.models.document_entity import DocumentEntity
    from argos.models.entity import Entity
    from argos.models.entity_alias import AliasRule, EntityAlias
    from argos.models.role_assignment import RoleAssignment
    from argos.models.role_branch import RoleBranch
    from argos.models.tech_item import CategoryType, TechItem
    from argos.models.technology_profile import TechnologyProfile, TechVerdict

    engine = create_async_engine(_DB_URL, poolclass=NullPool)
    Session = async_sessionmaker(bind=engine, expire_on_commit=False)
    sfx = uuid.uuid4().hex[:8]
    ns = type("NS", (), {})()
    entity_ids: list[uuid.UUID] = []
    branch_ids: list[uuid.UUID] = []
    item_ids: list[uuid.UUID] = []
    try:
        async with Session() as s:
            top = RoleBranch(name=f"zzarg346 위 {sfx}", description="위")
            s.add(top)
            await s.flush()
            leaves = [
                RoleBranch(name=f"zzarg346 {n} {sfx}", description=n, parent_id=top.id)
                for n in ("A", "B", "C")
            ]
            s.add_all(leaves)
            await s.flush()
            branch_ids += [top.id, *(b.id for b in leaves)]
            ents = [
                Entity(name=f"zzarg346 {n} {sfx}", normalized_key=f"zzarg346 {n} {sfx}")
                for n in ("tech", "alias", "company")
            ]
            s.add_all(ents)
            await s.flush()
            entity_ids += [e.id for e in ents]
            tech, alias, company = ents
            s.add(EntityAlias(alias_entity_id=alias.id, canonical_entity_id=tech.id, rule=AliasRule.MANUAL))
            s.add(TechnologyProfile(entity_id=tech.id, verdict=TechVerdict.TECHNOLOGY, described_doc_count=1))
            s.add(TechnologyProfile(entity_id=alias.id, verdict=TechVerdict.TECHNOLOGY))
            s.add(TechnologyProfile(entity_id=company.id, verdict=TechVerdict.NOT_TECHNOLOGY))
            item = TechItem(
                title=f"zzarg346 doc {sfx}",
                source_url=f"https://e.example/zzarg346/{uuid.uuid4()}",
                raw_content="x",
                category=CategoryType.MAINSTREAM,
            )
            s.add(item)
            await s.flush()
            item_ids.append(item.id)
            s.add(DocumentEntity(tech_item_id=item.id, entity_id=tech.id))
            if assign:
                s.add(
                    RoleAssignment(
                        entity_id=tech.id,
                        branch_id=leaves[0].id,
                        source=AssignmentSource.AUTO,
                        evidence=EVIDENCE,
                        assigned_at=ASSIGNED_AT,
                        run_id=RUN_ID,
                    )
                )
            await s.commit()
        ns.tech, ns.alias, ns.company = tech.id, alias.id, company.id
        ns.top = top.id
        ns.a, ns.b, ns.c = (b.id for b in leaves)
        ns.name, ns.sfx = tech.name, sfx
        ns.entity_ids = entity_ids  # 테스트가 더 심은 이름도 함께 지운다
        yield Session, ns
    finally:
        async with Session() as s:
            await s.execute(
                delete(ClassificationReport).where(
                    or_(
                        ClassificationReport.entity_id.in_(entity_ids),
                        ClassificationReport.target_name.like(f"zzarg346 % {sfx}"),
                    )
                )
            )
            await s.execute(delete(TechItem).where(TechItem.id.in_(item_ids)))
            await s.execute(delete(Entity).where(Entity.id.in_(entity_ids)))
            await s.execute(delete(RoleBranch).where(RoleBranch.id.in_(branch_ids)))
            await s.commit()
        await engine.dispose()


async def _row(Session, entity_id):
    from sqlalchemy import select

    from argos.models.role_assignment import RoleAssignment

    async with Session() as s:
        r = (
            await s.execute(select(RoleAssignment).where(RoleAssignment.entity_id == entity_id))
        ).scalar_one_or_none()
        if r is None:
            return None
        return (r.branch_id, r.source, r.unclassified_reason, r.evidence, r.assigned_at, r.run_id)


async def _reports(Session, entity_id):
    from sqlalchemy import select

    from argos.models.classification_report import ClassificationReport

    async with Session() as s:
        return (
            await s.execute(
                select(ClassificationReport)
                .where(ClassificationReport.entity_id == entity_id)
                .order_by(ClassificationReport.reported_at)
            )
        ).scalars().all()


async def _report(Session, entity_id, branch_id):
    from argos.services.classification_report import report_wrong_branch

    async with Session() as s:
        return await report_wrong_branch(s, entity_id, branch_id)


async def _undo(Session, report_id):
    from argos.services.classification_report import undo_report

    async with Session() as s:
        return await undo_report(s, report_id)


async def _targets(Session) -> set:
    from argos.brain.tech_classify_store import load_name_rows, select_targets

    async with Session() as s:
        rows = await load_name_rows(s)
    cfg = TaxonomyConfig(min_documents=1)
    return {r.entity_id for r, _d in select_targets(rows, cfg, all_names=True)}


async def test_report_moves_to_branch_as_manual_and_records_before_after() -> None:
    from argos.models.classification_report import ReportKind

    async with _seeded() as (Session, ns):
        rid = await _report(Session, ns.tech, ns.b)
        branch, source, reason, _ev, assigned_at, run_id = await _row(Session, ns.tech)
        assert (branch, source, reason, run_id) == (ns.b, AssignmentSource.MANUAL, None, None)
        assert assigned_at > ASSIGNED_AT
        (rep,) = await _reports(Session, ns.tech)
        assert rep.id == rid and rep.kind == ReportKind.WRONG_BRANCH
        assert rep.target_name == ns.name and rep.reverted_at is None
        assert rep.before["assignment"] == {
            "branch_id": str(ns.a),
            "branch_name": f"zzarg346 A {ns.sfx}",
            "source": "Auto",
            "unclassified_reason": None,
            "evidence": EVIDENCE,
            "assigned_at": rep.before["assignment"]["assigned_at"],
            "run_id": str(RUN_ID),
        }
        assert datetime.fromisoformat(rep.before["assignment"]["assigned_at"]) == ASSIGNED_AT
        assert rep.after == {
            "branch_id": str(ns.b),
            "branch_name": f"zzarg346 B {ns.sfx}",
            "parent_name": f"zzarg346 위 {ns.sfx}",
        }


async def test_report_none_leaves_unclassified_manual() -> None:
    from argos.services.classification_report import REPORTED_NONE

    async with _seeded() as (Session, ns):
        await _report(Session, ns.tech, None)
        branch, source, reason, *_ = await _row(Session, ns.tech)
        assert (branch, source, reason) == (None, AssignmentSource.MANUAL, REPORTED_NONE)
        (rep,) = await _reports(Session, ns.tech)
        assert rep.after == {"branch_id": None, "branch_name": None, "parent_name": None}


async def test_reported_name_is_not_an_auto_target_and_write_plan_cannot_overwrite() -> None:
    from argos.brain.tech_classify import AssignmentWrite, AssignPlan
    from argos.brain.tech_classify_store import write_plan

    for choose_none in (False, True):
        async with _seeded() as (Session, ns):
            assert ns.tech in await _targets(Session)
            await _report(Session, ns.tech, None if choose_none else ns.b)
            before = await _row(Session, ns.tech)
            assert ns.tech not in await _targets(Session)
            plan = AssignPlan(
                run_id=uuid.uuid4(),
                assignments=(
                    AssignmentWrite(
                        entity_id=ns.tech, key="k", display="d", branch_id=str(ns.c),
                        leaf_path=None, unclassified_reason=None, evidence={},
                    ),
                ),
                unassign=((ns.tech, "d"),),
            )
            async with Session() as s:
                await write_plan(s, plan)
                await s.commit()
            assert await _row(Session, ns.tech) == before


async def test_undo_restores_auto_row_exactly_and_makes_it_a_target_again() -> None:
    async with _seeded() as (Session, ns):
        original = await _row(Session, ns.tech)
        rid = await _report(Session, ns.tech, ns.b)
        report = await _undo(Session, rid)
        assert report.entity_id == ns.tech and report.reverted_at is not None
        assert await _row(Session, ns.tech) == original
        assert ns.tech in await _targets(Session)
        (rep,) = await _reports(Session, ns.tech)
        assert rep.reverted_at is not None


async def test_undo_without_previous_row_deletes_assignment() -> None:
    async with _seeded(assign=False) as (Session, ns):
        rid = await _report(Session, ns.tech, ns.b)
        (rep,) = await _reports(Session, ns.tech)
        assert rep.before == {"assignment": None}
        await _undo(Session, rid)
        assert await _row(Session, ns.tech) is None


async def test_second_report_wins_and_undo_returns_to_first_manual() -> None:
    async with _seeded() as (Session, ns):
        await _report(Session, ns.tech, ns.b)
        first = await _row(Session, ns.tech)
        second = await _report(Session, ns.tech, ns.c)
        assert (await _row(Session, ns.tech))[0] == ns.c
        assert len(await _reports(Session, ns.tech)) == 2
        await _undo(Session, second)
        assert await _row(Session, ns.tech) == first


async def test_undo_of_older_report_is_refused_and_changes_nothing() -> None:
    from argos.services.classification_report import ReportError

    async with _seeded() as (Session, ns):
        older = await _report(Session, ns.tech, ns.b)
        await _report(Session, ns.tech, ns.c)
        now = await _row(Session, ns.tech)
        with pytest.raises(ReportError) as err:
            await _undo(Session, older)
        assert err.value.message == "그 뒤에 다시 신고해서 되돌릴 수 없어요."
        assert await _row(Session, ns.tech) == now
        assert all(r.reverted_at is None for r in await _reports(Session, ns.tech))


async def test_undo_twice_is_refused() -> None:
    from argos.services.classification_report import ReportError

    async with _seeded() as (Session, ns):
        rid = await _report(Session, ns.tech, ns.b)
        await _undo(Session, rid)
        restored = await _row(Session, ns.tech)
        with pytest.raises(ReportError) as err:
            await _undo(Session, rid)
        assert err.value.message == "이미 되돌린 신고예요."
        assert await _row(Session, ns.tech) == restored
        with pytest.raises(ReportError) as err:
            await _undo(Session, uuid.uuid4())
        assert err.value.message == "신고를 찾을 수 없어요."


async def test_undo_when_previous_branch_was_deleted_removes_row() -> None:
    from sqlalchemy import delete

    from argos.models.role_branch import RoleBranch

    async with _seeded() as (Session, ns):
        rid = await _report(Session, ns.tech, ns.b)
        async with Session() as s:
            await s.execute(delete(RoleBranch).where(RoleBranch.id == ns.a))
            await s.commit()
        await _undo(Session, rid)
        assert await _row(Session, ns.tech) is None


async def test_undo_after_entity_deleted_is_refused() -> None:
    from sqlalchemy import delete

    from argos.models.entity import Entity
    from argos.services.classification_report import ReportError

    async with _seeded() as (Session, ns):
        rid = await _report(Session, ns.tech, ns.b)
        async with Session() as s:
            await s.execute(delete(Entity).where(Entity.id == ns.tech))
            await s.commit()
        with pytest.raises(ReportError) as err:
            await _undo(Session, rid)
        assert err.value.message == "이 기술이 더 이상 없어 되돌릴 수 없어요."


async def test_report_rejects_top_branch_unknown_branch_alias_and_not_technology() -> None:
    from argos.services.classification_report import ReportError

    async with _seeded() as (Session, ns):
        original = await _row(Session, ns.tech)
        for entity_id, branch_id in (
            (ns.tech, ns.top),
            (ns.tech, uuid.uuid4()),
            (ns.alias, ns.b),
            (ns.company, ns.b),
            (uuid.uuid4(), ns.b),
        ):
            with pytest.raises(ReportError):
                await _report(Session, entity_id, branch_id)
        assert await _row(Session, ns.tech) == original
        for eid in (ns.tech, ns.alias, ns.company):
            assert await _reports(Session, eid) == []
        assert await _row(Session, ns.alias) is None
        assert await _row(Session, ns.company) is None


async def test_report_keeps_neighbors_evidence() -> None:
    async with _seeded() as (Session, ns):
        await _report(Session, ns.tech, ns.b)
        assert (await _row(Session, ns.tech))[3] == {"neighbors": NEIGHBORS}
    async with _seeded(assign=False) as (Session, ns):
        await _report(Session, ns.tech, ns.b)
        assert (await _row(Session, ns.tech))[3] == {"neighbors": []}


async def test_same_session_sees_new_assignment_after_report() -> None:
    """같은 요청 세션이 바로 페이지를 다시 그린다 — 신고 전 배정이 보이면 안 된다."""
    from argos.services.classification_report import report_wrong_branch
    from argos.web.services.technology import fetch_current_choice, fetch_tech_page

    async with _seeded() as (Session, ns):
        async with Session() as s:
            assert await fetch_current_choice(s, ns.tech) == str(ns.a)
            await report_wrong_branch(s, ns.tech, ns.b)
            page = await fetch_tech_page(s, ns.tech)
            assert [b.id for b in page.branch_path] == [ns.top, ns.b]


async def test_reported_tech_is_listed_on_the_new_branch_page() -> None:
    from argos.web.services.technology import fetch_branch_page

    async with _seeded() as (Session, ns):
        await _report(Session, ns.tech, ns.b)
        async with Session() as s:
            new = await fetch_branch_page(s, ns.b)
            old = await fetch_branch_page(s, ns.a)
        assert [t.entity_id for g in new.groups for t in g.techs] == [ns.tech]
        assert [t.entity_id for g in old.groups for t in g.techs] == []


# --- ARG-347: "이건 비슷하지 않아요" -------------------------------------------


async def _add_tech(Session, ns, label: str) -> uuid.UUID:
    """기술 ``tech``와 같은 아래 갈래 A에 기술 하나를 더 심는다."""
    from argos.models.entity import Entity
    from argos.models.role_assignment import RoleAssignment
    from argos.models.technology_profile import TechnologyProfile, TechVerdict

    async with Session() as s:
        e = Entity(name=f"zzarg346 {label} {ns.sfx}", normalized_key=f"zzarg346 {label} {ns.sfx}")
        s.add(e)
        await s.flush()
        ns.entity_ids.append(e.id)
        s.add(TechnologyProfile(entity_id=e.id, verdict=TechVerdict.TECHNOLOGY))
        s.add(RoleAssignment(entity_id=e.id, branch_id=ns.a, evidence={}))
        await s.commit()
        return e.id


async def _not_similar(Session, entity_id, other_id):
    from argos.services.classification_report import report_not_similar

    async with Session() as s:
        return await report_not_similar(s, entity_id, other_id)


async def _similar_ids(Session, entity_id) -> set:
    from argos.web.services.similar import fetch_similar_techs

    async with Session() as s:
        return {t.entity_id for t in await fetch_similar_techs(s, entity_id)}


async def _blocks(Session, ns) -> list:
    from sqlalchemy import or_, select

    from argos.models.entity_pair_block import EntityPairBlock

    async with Session() as s:
        return (
            await s.execute(
                select(EntityPairBlock).where(
                    or_(
                        EntityPairBlock.low_entity_id.in_(ns.entity_ids),
                        EntityPairBlock.high_entity_id.in_(ns.entity_ids),
                    )
                )
            )
        ).scalars().all()


async def test_not_similar_hides_pair_both_ways_and_keeps_branches() -> None:
    from argos.models.classification_report import ReportKind
    from argos.models.entity_pair_block import PairBlockKind

    async with _seeded() as (Session, ns):
        other = await _add_tech(Session, ns, "other")
        third = await _add_tech(Session, ns, "third")
        rows = await _row(Session, ns.tech), await _row(Session, other)
        assert other in await _similar_ids(Session, ns.tech)
        rid = await _not_similar(Session, ns.tech, other)
        assert await _similar_ids(Session, ns.tech) == {third}
        assert await _similar_ids(Session, other) == {third}
        assert (await _row(Session, ns.tech), await _row(Session, other)) == rows
        (block,) = await _blocks(Session, ns)
        assert block.kind == PairBlockKind.NOT_SIMILAR
        assert (block.low_entity_id, block.high_entity_id) == tuple(sorted((ns.tech, other)))
        (rep,) = await _reports(Session, ns.tech)
        assert rep.id == rid and rep.kind == ReportKind.NOT_SIMILAR
        assert (rep.other_entity_id, rep.target_name) == (other, ns.name)
        assert rep.other_name == f"zzarg346 other {ns.sfx}"
        assert rep.before == {"blocked": False} and rep.after == {"blocked": True}


async def test_not_similar_twice_or_reversed_keeps_one_open_report() -> None:
    async with _seeded() as (Session, ns):
        other = await _add_tech(Session, ns, "other")
        rid = await _not_similar(Session, ns.tech, other)
        assert await _not_similar(Session, ns.tech, other) == rid
        assert await _not_similar(Session, other, ns.tech) == rid
        assert len(await _reports(Session, ns.tech)) == 1
        assert await _reports(Session, other) == []
        assert len(await _blocks(Session, ns)) == 1


async def test_not_similar_reverse_in_parallel_keeps_one_open_report() -> None:
    import asyncio

    async with _seeded() as (Session, ns):
        other = await _add_tech(Session, ns, "other")
        first, second = await asyncio.gather(
            _not_similar(Session, ns.tech, other), _not_similar(Session, other, ns.tech)
        )
        assert first == second
        assert len(await _reports(Session, ns.tech)) + len(await _reports(Session, other)) == 1


async def test_not_similar_undo_shows_pair_again() -> None:
    from argos.services.classification_report import ReportError

    async with _seeded() as (Session, ns):
        other = await _add_tech(Session, ns, "other")
        rid = await _not_similar(Session, ns.tech, other)
        report = await _undo(Session, rid)
        assert report.reverted_at is not None
        assert await _blocks(Session, ns) == []
        assert other in await _similar_ids(Session, ns.tech)
        assert ns.tech in await _similar_ids(Session, other)
        with pytest.raises(ReportError):
            await _undo(Session, rid)
        # 되돌린 뒤에는 새 신고가 된다.
        assert await _not_similar(Session, ns.tech, other) != rid


async def test_not_similar_survives_alias_canonical_change() -> None:
    from argos.models.entity_alias import AliasRule, EntityAlias

    async with _seeded() as (Session, ns):
        a2 = await _add_tech(Session, ns, "a2")
        b = await _add_tech(Session, ns, "b")
        rid = await _not_similar(Session, a2, b)
        async with Session() as s:  # 대표가 a2 -> tech 로 바뀐다
            s.add(EntityAlias(alias_entity_id=a2, canonical_entity_id=ns.tech, rule=AliasRule.MANUAL))
            await s.commit()
        assert b not in await _similar_ids(Session, ns.tech)
        assert ns.tech not in await _similar_ids(Session, b)
        # 오래된 화면의 재신고도 같은 신고로 접힌다.
        assert await _not_similar(Session, ns.tech, b) == rid
        await _undo(Session, rid)
        assert b in await _similar_ids(Session, ns.tech)


async def test_not_similar_rejects_self_alias_not_technology_and_unknown() -> None:
    from argos.services.classification_report import ReportError

    async with _seeded() as (Session, ns):
        other = await _add_tech(Session, ns, "other")
        for a, b in (
            (ns.tech, ns.tech),
            (ns.tech, ns.alias),
            (ns.alias, other),
            (ns.tech, ns.company),
            (ns.company, other),
            (ns.tech, uuid.uuid4()),
        ):
            with pytest.raises(ReportError) as err:
                await _not_similar(Session, a, b)
            assert err.value.message == "이 기술은 신고할 수 없어요."
        assert await _blocks(Session, ns) == []
        assert await _reports(Session, ns.tech) == []


# --- ARG-348: "이건 기술이 아니에요" -------------------------------------------

DESCRIBED_AT = datetime(2026, 1, 3, 4, 5, 6, 7000, tzinfo=timezone.utc)


async def _full_profile(Session, entity_id) -> None:
    """프로필의 모든 칸을 채운다 — 되돌리기가 그대로 복원하는지 보려고."""
    from sqlalchemy import update

    from argos.models.technology_profile import TechnologyProfile

    async with Session() as s:
        await s.execute(
            update(TechnologyProfile)
            .where(TechnologyProfile.entity_id == entity_id)
            .values(
                not_tech_reason=None, kind="framework", description="설명 한 줄", role_en="role",
                described_doc_count=7, described_at=DESCRIBED_AT, model="test-model",
            )
        )
        await s.commit()


async def _profile(Session, entity_id):
    from sqlalchemy import select

    from argos.models.technology_profile import TechnologyProfile as P

    async with Session() as s:
        row = (
            await s.execute(
                select(
                    P.verdict, P.not_tech_reason, P.kind, P.description, P.role_en,
                    P.described_doc_count, P.described_at, P.model,
                ).where(P.entity_id == entity_id)
            )
        ).one_or_none()
    return None if row is None else tuple(row)


async def _pins(Session, ns) -> set:
    from sqlalchemy import select

    from argos.models.not_technology_pin import NotTechnologyPin

    async with Session() as s:
        return set(
            await s.scalars(
                select(NotTechnologyPin.entity_id).where(
                    NotTechnologyPin.entity_id.in_(ns.entity_ids)
                )
            )
        )


async def _not_tech(Session, entity_id):
    from argos.services.classification_report import report_not_technology

    async with Session() as s:
        return await report_not_technology(s, entity_id)


async def _add_event(Session, ns) -> uuid.UUID:
    """``tech``를 언급한 문서가 든 사건 하나. 문서를 지우면 연결도 함께 지워진다."""
    from sqlalchemy import select

    from argos.models.document_entity import DocumentEntity
    from argos.models.event_document import EventDocument
    from argos.models.tech_event import TechEvent

    async with Session() as s:
        event = TechEvent(title=f"zzarg346 event {ns.sfx}", occurred_at=ASSIGNED_AT)
        s.add(event)
        await s.flush()
        item = await s.scalar(
            select(DocumentEntity.tech_item_id).where(DocumentEntity.entity_id == ns.tech)
        )
        s.add(EventDocument(event_id=event.id, tech_item_id=item))
        await s.commit()
        return event.id


async def _delete_event(Session, event_id) -> None:
    from sqlalchemy import delete

    from argos.models.tech_event import TechEvent

    async with Session() as s:
        await s.execute(delete(TechEvent).where(TechEvent.id == event_id))
        await s.commit()


async def _visible(Session, ns, other, event_id) -> tuple:
    """(기술 페이지, 사건 칩, 갈래 목록, 상대의 비슷한 역할)에 ``tech``가 보이는가."""
    from argos.web.services.technology import (
        fetch_branch_page,
        fetch_event_tech_chips,
        fetch_tech_page,
    )

    async with Session() as s:
        page = await fetch_tech_page(s, ns.tech)
        chips = await fetch_event_tech_chips(s, [event_id])
        branch = await fetch_branch_page(s, ns.a)
    return (
        page is not None,
        ns.tech in {c.entity_id for c in chips.get(event_id, [])},
        ns.tech in {t.entity_id for g in branch.groups for t in g.techs},
        ns.tech in await _similar_ids(Session, other),
    )


async def test_not_technology_pins_hides_page_chip_branch_and_similar() -> None:
    from argos.models.classification_report import ReportKind
    from argos.models.technology_profile import TechVerdict
    from argos.services.classification_report import REPORTED_NOT_TECH

    async with _seeded() as (Session, ns):
        other = await _add_tech(Session, ns, "other")
        event_id = await _add_event(Session, ns)
        try:
            assert await _visible(Session, ns, other, event_id) == (True,) * 4
            rid = await _not_tech(Session, ns.tech)
            assert await _visible(Session, ns, other, event_id) == (False,) * 4
            assert await _pins(Session, ns) == {ns.tech}
            assert (await _profile(Session, ns.tech))[:2] == (
                TechVerdict.NOT_TECHNOLOGY, REPORTED_NOT_TECH,
            )
            assert await _row(Session, ns.tech) is None
            (rep,) = await _reports(Session, ns.tech)
            assert rep.id == rid and rep.kind == ReportKind.NOT_TECHNOLOGY
            assert rep.target_name == ns.name and rep.reverted_at is None
            assert rep.after == {"verdict": "NotTechnology"}
            assert set(rep.before) == {"profile", "assignment"}
            # 오래된 화면에서 또 눌러도 유효 신고는 하나다.
            assert await _not_tech(Session, ns.tech) == rid
            assert len(await _reports(Session, ns.tech)) == 1
            await _undo(Session, rid)
            assert await _visible(Session, ns, other, event_id) == (True,) * 4
        finally:
            await _delete_event(Session, event_id)


async def test_not_technology_undo_restores_profile_and_assignment_exactly() -> None:
    async with _seeded() as (Session, ns):
        await _full_profile(Session, ns.tech)
        profile, row = await _profile(Session, ns.tech), await _row(Session, ns.tech)
        rid = await _not_tech(Session, ns.tech)
        report = await _undo(Session, rid)
        assert report.reverted_at is not None
        assert await _profile(Session, ns.tech) == profile
        assert await _row(Session, ns.tech) == row
        assert await _pins(Session, ns) == set()
        assert ns.tech in await _targets(Session)
        # 되돌린 뒤에는 새 신고가 된다.
        assert await _not_tech(Session, ns.tech) != rid


async def test_not_technology_undo_restores_manual_assignment() -> None:
    async with _seeded() as (Session, ns):
        await _report(Session, ns.tech, ns.b)
        manual = await _row(Session, ns.tech)
        rid = await _not_tech(Session, ns.tech)
        assert await _row(Session, ns.tech) is None
        await _undo(Session, rid)
        assert await _row(Session, ns.tech) == manual


async def test_not_technology_undo_when_previous_branch_was_deleted() -> None:
    from sqlalchemy import delete

    from argos.models.role_branch import RoleBranch

    async with _seeded() as (Session, ns):
        rid = await _not_tech(Session, ns.tech)
        async with Session() as s:
            await s.execute(delete(RoleBranch).where(RoleBranch.id == ns.a))
            await s.commit()
        await _undo(Session, rid)
        assert await _row(Session, ns.tech) is None
        assert await _pins(Session, ns) == set()


async def test_older_wrong_branch_undo_refused_after_not_technology() -> None:
    from argos.services.classification_report import ReportError

    async with _seeded() as (Session, ns):
        older = await _report(Session, ns.tech, ns.b)
        newer = await _not_tech(Session, ns.tech)
        with pytest.raises(ReportError) as err:
            await _undo(Session, older)
        assert err.value.message == "그 뒤에 다시 신고해서 되돌릴 수 없어요."
        assert await _row(Session, ns.tech) is None
        assert await _pins(Session, ns) == {ns.tech}
        # 나중 것을 되돌리면 앞의 것도 되돌릴 수 있다.
        await _undo(Session, newer)
        await _undo(Session, older)
        assert (await _row(Session, ns.tech))[0] == ns.a


async def test_not_technology_rejects_alias_non_technology_and_unknown() -> None:
    from argos.services.classification_report import ReportError

    async with _seeded() as (Session, ns):
        for eid in (ns.alias, ns.company, uuid.uuid4()):
            with pytest.raises(ReportError) as err:
                await _not_tech(Session, eid)
            assert err.value.message == "이 기술은 신고할 수 없어요."
        assert await _pins(Session, ns) == set()


async def test_pinned_name_is_not_a_target_even_with_all_and_names() -> None:
    from argos.brain.tech_classify_store import load_name_rows, pinned_entity_ids, select_targets

    async with _seeded() as (Session, ns):
        await _not_tech(Session, ns.tech)
        async with Session() as s:
            assert ns.tech in await pinned_entity_ids(s)
            rows = await load_name_rows(s)
        (row,) = [r for r in rows if r.entity_id == ns.tech]
        assert row.pinned
        cfg = TaxonomyConfig(min_documents=1)
        # --all, --name(그 이름만 넘기고 all_names), 하루 배치 모두.
        assert ns.tech not in await _targets(Session)
        assert select_targets([row], cfg, all_names=True) == []
        assert select_targets([row], cfg) == []


def _overwrite_plan(entity_id, branch_id):
    from argos.brain.tech_classify import AssignmentWrite, AssignPlan, ProfileWrite
    from argos.models.technology_profile import TechVerdict

    return AssignPlan(
        run_id=uuid.uuid4(),
        profiles=(ProfileWrite(entity_id, "k", "d", TechVerdict.TECHNOLOGY, description="새 설명"),),
        assignments=(
            AssignmentWrite(
                entity_id=entity_id, key="k", display="d", branch_id=str(branch_id),
                leaf_path=None, unclassified_reason=None, evidence={},
            ),
        ),
    )


async def test_write_plan_made_before_the_report_does_not_overwrite_pin() -> None:
    from argos.brain.tech_classify_store import write_plan

    async with _seeded() as (Session, ns):
        plan = _overwrite_plan(ns.tech, ns.c)  # 신고 전에 세운 계획
        await _not_tech(Session, ns.tech)
        profile = await _profile(Session, ns.tech)
        async with Session() as s:
            assert await write_plan(s, plan) == 0
            await s.commit()
        assert await _profile(Session, ns.tech) == profile
        assert await _row(Session, ns.tech) is None


async def test_report_waits_for_a_running_write_plan_and_wins() -> None:
    """밤 처리가 고정을 읽은 뒤 쓰는 사이에 신고가 끼어도 사람의 결정이 남는다."""
    import asyncio

    from argos.brain.tech_classify_store import write_plan
    from argos.models.technology_profile import TechVerdict

    async with _seeded() as (Session, ns):
        async with Session() as s:
            await write_plan(s, _overwrite_plan(ns.tech, ns.c))  # 아직 커밋 전
            task = asyncio.create_task(_not_tech(Session, ns.tech))
            await asyncio.sleep(0.3)
            assert not task.done()
            await s.commit()
        await task
        assert (await _profile(Session, ns.tech))[0] == TechVerdict.NOT_TECHNOLOGY
        assert await _row(Session, ns.tech) is None


async def test_pin_follows_new_canonical() -> None:
    from argos.brain.tech_classify_store import load_name_rows, pinned_entity_ids, write_plan
    from argos.models.entity_alias import AliasRule, EntityAlias

    async with _seeded() as (Session, ns):
        new = await _add_tech(Session, ns, "canon")
        await _not_tech(Session, ns.tech)
        async with Session() as s:  # tech -> new 의 별칭이 된다
            s.add(EntityAlias(alias_entity_id=ns.tech, canonical_entity_id=new, rule=AliasRule.MANUAL))
            await s.commit()
        profile, row = await _profile(Session, new), await _row(Session, new)
        async with Session() as s:
            assert {ns.tech, new} <= await pinned_entity_ids(s)
            (name_row,) = [r for r in await load_name_rows(s) if r.entity_id == new]
            assert name_row.pinned
            assert await write_plan(s, _overwrite_plan(new, ns.c)) == 0
            await s.commit()
        assert await _profile(Session, new) == profile
        assert await _row(Session, new) == row


async def test_targets_and_write_plan_work_without_pin_table() -> None:
    from sqlalchemy import text

    from argos.brain.tech_classify_store import (
        load_name_rows,
        pinned_entity_ids,
        select_targets,
        write_plan,
    )

    async with _seeded() as (Session, ns):
        async with Session() as s:  # 커밋하지 않는다 — 표는 되살아난다
            await s.execute(text("DROP TABLE not_technology_pins"))
            assert await pinned_entity_ids(s) == set()
            rows = await load_name_rows(s)
            cfg = TaxonomyConfig(min_documents=1)
            assert ns.tech in {r.entity_id for r, _d in select_targets(rows, cfg, all_names=True)}
            assert await write_plan(s, _overwrite_plan(ns.tech, ns.c)) == 2
            await s.rollback()


async def test_events_and_documents_are_untouched_by_report() -> None:
    from sqlalchemy import select

    from argos.models.document_entity import DocumentEntity
    from argos.models.event_document import EventDocument
    from argos.models.tech_event import TechEvent

    async with _seeded() as (Session, ns):
        event_id = await _add_event(Session, ns)

        async def _state():
            async with Session() as s:
                return (
                    (await s.execute(
                        select(TechEvent.title, TechEvent.updated_at).where(TechEvent.id == event_id)
                    )).all(),
                    (await s.execute(
                        select(EventDocument.id).where(EventDocument.event_id == event_id)
                    )).all(),
                    (await s.execute(
                        select(DocumentEntity.id).where(DocumentEntity.entity_id == ns.tech)
                    )).all(),
                )

        try:
            before = await _state()
            await _undo(Session, await _not_tech(Session, ns.tech))
            await _not_tech(Session, ns.tech)
            assert await _state() == before
        finally:
            await _delete_event(Session, event_id)
