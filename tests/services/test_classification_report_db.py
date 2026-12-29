"""ARG-346: "분류가 틀렸어요" 신고·되돌리기 — DB 기반(없으면 self-skip)."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest
from sqlalchemy import select as _select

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


# --- ARG-349: "다른 기술이 하나로 합쳐졌어요" ----------------------------------

_ALIAS_EVIDENCE = {"edges": [{"rule": "Spacing", "a": "x", "b": "y"}]}


async def _merged(Session, entity_id, alias_id):
    from argos.services.classification_report import report_wrongly_merged

    async with Session() as s:
        return await report_wrongly_merged(s, entity_id, alias_id)


async def _alias_rows(Session, ns) -> dict:
    from sqlalchemy import select

    from argos.models.entity_alias import EntityAlias

    async with Session() as s:
        rows = (
            await s.execute(
                select(EntityAlias).where(EntityAlias.alias_entity_id.in_(ns.entity_ids))
            )
        ).scalars().all()
    return {r.alias_entity_id: (r.canonical_entity_id, r.rule.value, r.evidence) for r in rows}


async def _page(Session, entity_id):
    from argos.web.services.technology import fetch_tech_page

    async with Session() as s:
        return await fetch_tech_page(s, entity_id)


async def _prepare_alias(Session, ns) -> None:
    """심어 둔 별칭에 규칙·근거·프로필 내용·배정을 채운다."""
    from sqlalchemy import update

    from argos.models.entity_alias import AliasRule, EntityAlias
    from argos.models.role_assignment import RoleAssignment
    from argos.models.technology_profile import TechnologyProfile

    async with Session() as s:
        await s.execute(
            update(EntityAlias)
            .where(EntityAlias.alias_entity_id == ns.alias)
            .values(rule=AliasRule.SPACING, evidence=_ALIAS_EVIDENCE)
        )
        await s.execute(
            update(TechnologyProfile)
            .where(TechnologyProfile.entity_id == ns.alias)
            .values(description="옛 설명", described_doc_count=3)
        )
        s.add(
            RoleAssignment(
                entity_id=ns.alias, branch_id=ns.b, evidence=EVIDENCE, assigned_at=ASSIGNED_AT
            )
        )
        await s.commit()


async def test_detach_removes_alias_and_name_from_page() -> None:
    from argos.models.classification_report import ReportKind
    from argos.models.entity_pair_block import PairBlockKind

    async with _seeded() as (Session, ns):
        before = await _page(Session, ns.tech)
        assert [r.entity_id for r in before.alias_refs] == [ns.alias]
        assert f"zzarg346 alias {ns.sfx}" in before.aliases
        rid = await _merged(Session, ns.tech, ns.alias)
        page = await _page(Session, ns.tech)
        assert page.alias_refs == () and f"zzarg346 alias {ns.sfx}" not in page.aliases
        assert await _alias_rows(Session, ns) == {}
        (block,) = await _blocks(Session, ns)
        assert block.kind == PairBlockKind.NOT_ALIAS
        assert {block.low_entity_id, block.high_entity_id} == {ns.tech, ns.alias}
        (rep,) = await _reports(Session, ns.tech)
        assert (rep.id, rep.kind, rep.other_entity_id) == (rid, ReportKind.WRONGLY_MERGED, ns.alias)
        assert rep.other_name == f"zzarg346 alias {ns.sfx}"
        with pytest.raises(Exception, match="뗄 수 없는 이름이에요."):
            await _merged(Session, ns.tech, ns.alias)
        assert len(await _reports(Session, ns.tech)) == 1


async def test_detached_name_with_stale_profile_has_no_page_until_night() -> None:
    async with _seeded() as (Session, ns):
        await _prepare_alias(Session, ns)
        await _merged(Session, ns.tech, ns.alias)
        assert await _page(Session, ns.alias) is None
        assert await _profile(Session, ns.alias) is None
        assert await _row(Session, ns.alias) is None


async def test_detached_spelling_not_listed_when_canonical_pattern_matches_it() -> None:
    from sqlalchemy import update

    from argos.models.document_entity import DocumentEntity
    from argos.models.entity import Entity
    from argos.models.entity_alias import AliasRule, EntityAlias
    from argos.models.tech_item import TechItem

    async with _seeded() as (Session, ns):
        key, other = f"zzarg{ns.sfx}node js", f"zzarg{ns.sfx}nodejs"
        async with Session() as s:
            await s.execute(
                update(Entity).where(Entity.id == ns.tech).values(name=key, normalized_key=key)
            )
            detached = Entity(name=other, normalized_key=other)
            s.add(detached)
            await s.flush()
            ns.entity_ids.append(detached.id)
            s.add(EntityAlias(alias_entity_id=detached.id, canonical_entity_id=ns.tech, rule=AliasRule.SPACING))
            item = await s.scalar(
                _select(DocumentEntity.tech_item_id)
                .where(DocumentEntity.entity_id == ns.tech)
            )
            await s.execute(
                update(TechItem)
                .where(TechItem.id == item)
                .values(raw_content=f"{other.upper()} {other.upper()} and {key}")
            )
            await s.commit()
        assert (await _page(Session, ns.tech)).name == other.upper()
        await _merged(Session, ns.tech, detached.id)
        page = await _page(Session, ns.tech)
        assert page.name == key
        assert not [n for n in page.aliases if n.casefold() == other]


async def test_detach_undo_restores_alias_rule_evidence_profile_assignment() -> None:
    async with _seeded() as (Session, ns):
        await _prepare_alias(Session, ns)
        alias = (await _alias_rows(Session, ns))[ns.alias]
        profile, row = await _profile(Session, ns.alias), await _row(Session, ns.alias)
        rid = await _merged(Session, ns.tech, ns.alias)
        async with Session() as s:  # 그 사이 생긴 프로필은 버린다
            from argos.models.technology_profile import TechnologyProfile, TechVerdict

            s.add(TechnologyProfile(entity_id=ns.alias, verdict=TechVerdict.NOT_TECHNOLOGY))
            await s.commit()
        await _undo(Session, rid)
        assert (await _alias_rows(Session, ns))[ns.alias] == alias
        assert await _profile(Session, ns.alias) == profile
        assert await _row(Session, ns.alias) == row
        assert await _blocks(Session, ns) == []


@pytest.mark.parametrize("change", ["canonical_folded", "name_folded", "name_is_canonical"])
async def test_detach_undo_refused_when_group_changed(change) -> None:
    from argos.models.entity_alias import AliasRule, EntityAlias

    async with _seeded() as (Session, ns):
        rid = await _merged(Session, ns.tech, ns.alias)
        third = await _add_tech(Session, ns, "third")
        pair = {
            "canonical_folded": (ns.tech, third),
            "name_folded": (ns.alias, third),
            "name_is_canonical": (third, ns.alias),
        }[change]
        async with Session() as s:
            s.add(EntityAlias(alias_entity_id=pair[0], canonical_entity_id=pair[1], rule=AliasRule.SPACING))
            await s.commit()
        rows = await _alias_rows(Session, ns)
        with pytest.raises(Exception, match="그 사이 이름 묶음이 바뀌어 되돌릴 수 없어요."):
            await _undo(Session, rid)
        assert await _alias_rows(Session, ns) == rows
        assert len(await _blocks(Session, ns)) == 1


async def test_detach_undo_refused_after_newer_report_on_detached_name() -> None:
    from argos.models.technology_profile import TechnologyProfile, TechVerdict

    async with _seeded() as (Session, ns):
        rid = await _merged(Session, ns.tech, ns.alias)
        async with Session() as s:
            s.add(TechnologyProfile(entity_id=ns.alias, verdict=TechVerdict.TECHNOLOGY))
            await s.commit()
        await _not_tech(Session, ns.alias)
        with pytest.raises(Exception, match="그 뒤에 다시 신고해서"):
            await _undo(Session, rid)
        assert await _alias_rows(Session, ns) == {}


async def test_record_only_report_and_undo() -> None:
    async with _seeded() as (Session, ns):
        other = await _add_tech(Session, ns, "solo")
        rid = await _merged(Session, other, None)
        assert await _merged(Session, other, None) == rid  # 겹치지 않는다
        (rep,) = await _reports(Session, other)
        assert (rep.other_entity_id, rep.other_name, rep.before) == (None, None, {})
        assert await _blocks(Session, ns) == []
        await _undo(Session, rid)
        (rep,) = await _reports(Session, other)
        assert rep.reverted_at is not None


async def test_post_without_alias_when_aliases_exist_is_refused() -> None:
    async with _seeded() as (Session, ns):
        with pytest.raises(Exception, match="뗄 이름을 골라 주세요."):
            await _merged(Session, ns.tech, None)
        with pytest.raises(Exception, match="뗄 수 없는 이름이에요."):
            await _merged(Session, ns.tech, ns.company)
        with pytest.raises(Exception, match="이 기술은 신고할 수 없어요."):
            await _merged(Session, ns.alias, None)
        assert await _reports(Session, ns.tech) == []


async def test_apply_aliases_does_not_reattach_detached_name() -> None:
    from sqlalchemy import update

    from argos.brain import alias_store
    from argos.models.entity import Entity

    async with _seeded() as (Session, ns):
        key, spaced = f"zzarg{ns.sfx}hug face", f"zzarg{ns.sfx}hugface"
        async with Session() as s:
            await s.execute(update(Entity).where(Entity.id == ns.tech).values(name=key, normalized_key=key))
            await s.execute(
                update(Entity).where(Entity.id == ns.alias).values(name=spaced, normalized_key=spaced)
            )
            await s.commit()

        def _mine(plan):
            return [link for link in plan.added if link.alias_id in ns.entity_ids]

        await _merged(Session, ns.tech, ns.alias)
        async with Session() as s:
            assert _mine(await alias_store.plan_aliases(s)) == []
        rid = (await _reports(Session, ns.tech))[0].id
        await _undo(Session, rid)
        # 신고 전에 세운 계획도 쓰기 단계에서 걸린다.
        from argos.models.entity_alias import EntityAlias
        from sqlalchemy import delete

        async with Session() as s:
            await s.execute(delete(EntityAlias).where(EntityAlias.alias_entity_id == ns.alias))
            await s.commit()
        async with Session() as s:
            stale = await alias_store.plan_aliases(s)
        links = tuple(_mine(stale))
        assert len(links) == 1
        stale = alias_store.AliasPlan(added=links, removed=(), unchanged=0, held=(), groups=1)
        async with Session() as s:
            from argos.models.entity_alias import AliasRule

            s.add(EntityAlias(alias_entity_id=ns.alias, canonical_entity_id=ns.tech, rule=AliasRule.SPACING))
            await s.commit()
        await _merged(Session, ns.tech, ns.alias)
        async with Session() as s:
            assert await alias_store.apply_aliases(s, stale) == 0
            await s.commit()
        assert await _alias_rows(Session, ns) == {}


async def test_detached_name_is_first_target_and_ignores_min_documents() -> None:
    from argos.brain.tech_classify_store import load_name_rows, select_targets
    from argos.models.document_entity import DocumentEntity

    async with _seeded() as (Session, ns):
        async with Session() as s:
            item = await s.scalar(
                _select(DocumentEntity.tech_item_id)
                .where(DocumentEntity.entity_id == ns.tech)
            )
            s.add(DocumentEntity(tech_item_id=item, entity_id=ns.alias))
            await s.commit()
        await _merged(Session, ns.tech, ns.alias)
        async with Session() as s:
            rows = await load_name_rows(s)
        picked = select_targets(rows, TaxonomyConfig(min_documents=50))
        assert (picked[0][0].entity_id, picked[0][1]) == (ns.alias, True)
        assert picked[0][0].detached


async def test_write_plan_skips_a_name_that_is_an_alias_again() -> None:
    from argos.brain.tech_classify_store import write_plan

    async with _seeded(assign=False) as (Session, ns):
        rid = await _merged(Session, ns.tech, ns.alias)
        plan = _overwrite_plan(ns.alias, ns.c)  # 떼어진 동안 세운 계획
        await _undo(Session, rid)
        profile = await _profile(Session, ns.alias)
        async with Session() as s:
            assert await write_plan(s, plan) == 0
            await s.commit()
        assert await _profile(Session, ns.alias) == profile
        assert await _row(Session, ns.alias) is None


async def test_alias_names_works_without_block_table() -> None:
    from sqlalchemy import text

    from argos.brain import alias_store
    from argos.brain.tech_classify_store import load_name_rows
    from argos.services.technology_names import names_for

    async with _seeded() as (Session, ns):
        async with Session() as s:  # 커밋하지 않는다 — 표는 되살아난다
            await s.execute(text("DROP TABLE entity_pair_blocks"))
            plan = await alias_store.plan_aliases(s)
            await alias_store.apply_aliases(s, plan)
            assert await load_name_rows(s)
            assert await names_for(s, ns.name) is not None
            await s.rollback()


async def test_apply_aliases_skips_a_name_that_got_an_alias_row_after_planning() -> None:
    from argos.brain import alias_store
    from argos.brain.entity_aliases import AliasLink
    from argos.models.entity_alias import AliasRule

    async with _seeded() as (Session, ns):
        other = await _add_tech(Session, ns, "other")
        link = AliasLink(ns.alias, other, "a", "o", AliasRule.SPACING)  # ns.alias는 이미 붙어 있다
        plan = alias_store.AliasPlan(added=(link,), removed=(), unchanged=0, held=(), groups=1)
        rows = await _alias_rows(Session, ns)
        async with Session() as s:
            assert await alias_store.apply_aliases(s, plan) == 0
            await s.commit()
        assert await _alias_rows(Session, ns) == rows


@pytest.mark.parametrize("side", ["canonical", "alias"])
async def test_apply_aliases_never_chains_after_a_detach_is_undone(side) -> None:
    """떼어 둔 사이 세운 계획을 되돌린 뒤에 써도 별칭의 별칭이 생기지 않는다."""
    from argos.brain import alias_store
    from argos.brain.entity_aliases import AliasLink
    from argos.models.entity_alias import AliasRule

    async with _seeded() as (Session, ns):
        other = await _add_tech(Session, ns, "other")
        rows = await _alias_rows(Session, ns)
        report = await _merged(Session, ns.tech, ns.alias)
        # canonical: other -> alias(되돌리면 다시 별칭), alias: tech(되돌리면 다시 대표) -> other
        ends = (other, ns.alias) if side == "canonical" else (ns.tech, other)
        link = AliasLink(*ends, "a", "c", AliasRule.SPACING)
        plan = alias_store.AliasPlan(added=(link,), removed=(), unchanged=0, held=(), groups=1)
        await _undo(Session, report)
        async with Session() as s:
            assert await alias_store.apply_aliases(s, plan) == 0
            await s.commit()
        assert await _alias_rows(Session, ns) == rows


@pytest.mark.parametrize("kind", ["branch", "not_tech"])
async def test_report_made_while_alias_plan_waits_keeps_the_canonical(kind) -> None:
    """대표를 바꾸는 계획이 확인을 기다리는 사이 한 신고가 가려지지 않는다."""
    from argos.brain import alias_store
    from argos.brain.entity_aliases import AliasLink
    from argos.models.entity_alias import AliasRule

    async with _seeded() as (Session, ns):
        await _prepare_alias(Session, ns)  # alias -> tech (Spacing)
        rows = await _alias_rows(Session, ns)
        other = await _add_tech(Session, ns, "other")
        extra = await _add_tech(Session, ns, "extra")
        plan = alias_store.AliasPlan(
            added=(
                AliasLink(ns.tech, ns.alias, "t", "a", AliasRule.SPACING),  # 대표 바꿈
                AliasLink(other, extra, "o", "e", AliasRule.SPACING),  # 상관없는 묶음
            ),
            removed=(AliasLink(ns.alias, ns.tech, "a", "t", AliasRule.SPACING),),
            unchanged=0,
            held=(),
            groups=2,
        )
        if kind == "branch":
            await _report(Session, ns.tech, ns.b)
        else:
            await _not_tech(Session, ns.tech)
        async with Session() as s:
            assert await alias_store.apply_aliases(s, plan) == 1
            await s.commit()
        after = await _alias_rows(Session, ns)
        assert after.pop(other)[0] == extra
        assert after == rows


async def test_reported_not_technology_stays_hidden_when_its_alias_grows() -> None:
    from sqlalchemy import delete, update

    from argos.brain import alias_store
    from argos.models.document_entity import DocumentEntity
    from argos.models.entity import Entity
    from argos.models.entity_alias import AliasRule, EntityAlias
    from argos.models.tech_item import CategoryType, TechItem

    async with _seeded() as (Session, ns):
        key, spaced = f"zzarg{ns.sfx}hug face", f"zzarg{ns.sfx}hugface"
        items: list = []
        try:
            async with Session() as s:
                for eid, name in ((ns.tech, key), (ns.alias, spaced)):
                    await s.execute(
                        update(Entity).where(Entity.id == eid).values(name=name, normalized_key=name)
                    )
                await s.execute(
                    update(EntityAlias)
                    .where(EntityAlias.alias_entity_id == ns.alias)
                    .values(rule=AliasRule.SPACING)
                )
                await s.commit()
            await _not_tech(Session, ns.tech)
            async with Session() as s:
                for _ in range(3):
                    item = TechItem(
                        title="zzarg317",
                        source_url=f"https://e.example/zzarg317/{uuid.uuid4()}",
                        raw_content="x",
                        category=CategoryType.MAINSTREAM,
                    )
                    s.add(item)
                    await s.flush()
                    items.append(item.id)
                    s.add(DocumentEntity(tech_item_id=item.id, entity_id=ns.alias))
                await s.commit()
            async with Session() as s:
                await alias_store.apply_aliases(s, await alias_store.plan_aliases(s))
                await s.commit()
            assert (await _alias_rows(Session, ns))[ns.alias][0] == ns.tech
            # 화면은 어느 표기로 들어와도 대표로 접어서 연다.
            assert await _page(Session, ns.tech) is None
        finally:
            async with Session() as s:
                await s.execute(delete(TechItem).where(TechItem.id.in_(items)))
                await s.commit()


async def test_night_description_name_skips_detached_spelling() -> None:
    from sqlalchemy import update

    from argos.brain.tech_classify_store import build_inputs, load_name_rows
    from argos.models.document_entity import DocumentEntity
    from argos.models.entity import Entity
    from argos.models.tech_item import TechItem

    async with _seeded() as (Session, ns):
        key, other = f"zzarg{ns.sfx}node js", f"zzarg{ns.sfx}nodejs"
        async with Session() as s:
            await s.execute(
                update(Entity).where(Entity.id == ns.tech).values(name=key, normalized_key=key)
            )
            await s.execute(
                update(Entity).where(Entity.id == ns.alias).values(name=other, normalized_key=other)
            )
            item = await s.scalar(
                _select(DocumentEntity.tech_item_id).where(DocumentEntity.entity_id == ns.tech)
            )
            await s.execute(
                update(TechItem)
                .where(TechItem.id == item)
                .values(raw_content=f"{other.upper()} {other.upper()} and {key}")
            )
            await s.commit()
        await _merged(Session, ns.tech, ns.alias)
        cfg = TaxonomyConfig(min_documents=1)
        async with Session() as s:
            rows = await load_name_rows(s)
            selected = [(r, True) for r in rows if r.entity_id == ns.tech]
            (target,) = await build_inputs(s, selected, cfg, all_rows=rows)
        assert target.display.casefold() == key


# --- ARG-350: "이 사건에 다른 소식이 섞였어요" --------------------------------


@asynccontextmanager
async def _seeded_events(*, title: str | None = "zzarg350 사건"):
    """사건 1 + 기사 연결 1, 그 사건에 흡수된 툼스톤 1."""
    from sqlalchemy import delete
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    from argos.models.classification_report import ClassificationReport
    from argos.models.event_document import EventDocument
    from argos.models.tech_event import TechEvent
    from argos.models.tech_item import CategoryType, TechItem

    engine = create_async_engine(_DB_URL, poolclass=NullPool)
    Session = async_sessionmaker(bind=engine, expire_on_commit=False)
    ns = type("NS", (), {})()
    async with Session() as s:
        event = TechEvent(title=title, summary="요약", occurred_at=ASSIGNED_AT)
        item = TechItem(
            title="zzarg350 doc",
            source_url=f"https://e.example/zzarg350/{uuid.uuid4()}",
            raw_content="x",
            category=CategoryType.MAINSTREAM,
        )
        s.add_all([event, item])
        await s.flush()
        tomb = TechEvent(title="zzarg350 흡수", occurred_at=ASSIGNED_AT, merged_into_id=event.id)
        s.add_all([tomb, EventDocument(event_id=event.id, tech_item_id=item.id)])
        await s.commit()
    ns.event, ns.tomb, ns.item = event.id, tomb.id, item.id
    try:
        yield Session, ns
    finally:
        async with Session() as s:
            await s.execute(
                delete(ClassificationReport).where(ClassificationReport.event_id == ns.event)
            )
            await s.execute(delete(TechEvent).where(TechEvent.id == ns.tomb))
            await s.execute(delete(TechEvent).where(TechEvent.id == ns.event))
            await s.execute(delete(TechItem).where(TechItem.id == ns.item))
            await s.commit()
        await engine.dispose()


async def _event_reports(Session, event_id):
    from sqlalchemy import select

    from argos.models.classification_report import ClassificationReport

    async with Session() as s:
        return (
            await s.scalars(
                select(ClassificationReport)
                .where(ClassificationReport.event_id == event_id)
                .order_by(ClassificationReport.reported_at)
            )
        ).all()


async def _report_mixed(Session, event_id):
    from argos.services.classification_report import report_mixed_event

    async with Session() as s:
        return await report_mixed_event(s, event_id)


async def _event_state(Session, event_id):
    from sqlalchemy import select

    from argos.models.event_document import EventDocument
    from argos.models.tech_event import TechEvent

    async with Session() as s:
        e = await s.get(TechEvent, event_id)
        docs = (
            await s.scalars(
                select(EventDocument.tech_item_id).where(EventDocument.event_id == event_id)
            )
        ).all()
        return (e.title, e.summary, e.merged_into_id, e.updated_at, list(docs))


async def test_mixed_event_records_once_and_leaves_event_unchanged():
    from argos.models.classification_report import ReportKind

    async with _seeded_events() as (Session, ns):
        state = await _event_state(Session, ns.event)

        first = await _report_mixed(Session, ns.event)
        second = await _report_mixed(Session, ns.event)

        assert first == second
        [report] = await _event_reports(Session, ns.event)
        assert report.id == first
        assert report.kind == ReportKind.MIXED_EVENT
        assert report.target_name == "zzarg350 사건"
        assert (report.entity_id, report.other_entity_id, report.other_name) == (None, None, None)
        assert (report.before, report.after, report.reverted_at) == ({}, {}, None)
        assert await _event_state(Session, ns.event) == state


async def test_mixed_event_without_title_is_named_so():
    async with _seeded_events(title=None) as (Session, ns):
        await _report_mixed(Session, ns.event)
        [report] = await _event_reports(Session, ns.event)
        assert report.target_name == "제목 없음"


async def test_mixed_event_concurrent_reports_return_same_id():
    import asyncio

    async with _seeded_events() as (Session, ns):
        ids = await asyncio.gather(*(_report_mixed(Session, ns.event) for _ in range(4)))

        assert len(set(ids)) == 1
        assert len(await _event_reports(Session, ns.event)) == 1


async def test_mixed_event_on_tombstone_records_survivor():
    async with _seeded_events() as (Session, ns):
        first = await _report_mixed(Session, ns.tomb)

        assert await _report_mixed(Session, ns.event) == first
        [report] = await _event_reports(Session, ns.event)
        assert report.target_name == "zzarg350 사건"
        assert await _event_reports(Session, ns.tomb) == []


async def test_mixed_event_unknown_event_is_refused():
    from argos.services.classification_report import ReportError

    async with _seeded_events() as (Session, _ns):
        with pytest.raises(ReportError, match="이 사건을 찾을 수 없어요."):
            await _report_mixed(Session, uuid.uuid4())


async def test_mixed_event_undo_then_report_again_makes_new_row():
    from argos.services.classification_report import undo_report

    async with _seeded_events() as (Session, ns):
        state = await _event_state(Session, ns.event)
        first = await _report_mixed(Session, ns.event)
        async with Session() as s:
            await undo_report(s, first)

        second = await _report_mixed(Session, ns.event)

        assert second != first
        old, new = await _event_reports(Session, ns.event)
        assert old.id == first and old.reverted_at is not None
        assert new.id == second and new.reverted_at is None
        assert await _event_state(Session, ns.event) == state


# --- ARG-317: 고친 분류는 대표 이름 재계산과 밤 쓰기를 견딘다 ------------------


@pytest.mark.parametrize("choice", ["branch", "none"])
async def test_manual_branch_keeps_the_canonical_when_the_other_spelling_grows(choice) -> None:
    from sqlalchemy import delete, update

    from argos.brain import alias_store
    from argos.models.document_entity import DocumentEntity
    from argos.models.entity import Entity
    from argos.models.entity_alias import AliasRule, EntityAlias
    from argos.models.tech_item import CategoryType, TechItem

    async with _seeded() as (Session, ns):
        key, spaced = f"zzarg{ns.sfx}hug face", f"zzarg{ns.sfx}hugface"
        items: list = []
        try:
            async with Session() as s:
                await s.execute(
                    update(Entity).where(Entity.id == ns.tech).values(name=key, normalized_key=key)
                )
                await s.execute(
                    update(Entity)
                    .where(Entity.id == ns.alias)
                    .values(name=spaced, normalized_key=spaced)
                )
                await s.execute(
                    update(EntityAlias)
                    .where(EntityAlias.alias_entity_id == ns.alias)
                    .values(rule=AliasRule.SPACING)
                )
                await s.commit()
            branch = ns.b if choice == "branch" else None
            await _report(Session, ns.tech, branch)
            async with Session() as s:
                for _ in range(3):
                    item = TechItem(
                        title="zzarg317",
                        source_url=f"https://e.example/zzarg317/{uuid.uuid4()}",
                        raw_content="x",
                        category=CategoryType.MAINSTREAM,
                    )
                    s.add(item)
                    await s.flush()
                    items.append(item.id)
                    s.add(DocumentEntity(tech_item_id=item.id, entity_id=ns.alias))
                await s.commit()

            async with Session() as s:
                await alias_store.apply_aliases(s, await alias_store.plan_aliases(s))
                await s.commit()
            assert (await _alias_rows(Session, ns))[ns.alias][0] == ns.tech
            assert not {ns.tech, ns.alias} & await _targets(Session)
            path = (await _page(Session, ns.tech)).branch_path
            assert [b.id for b in path] == ([ns.top, ns.b] if branch else [])
            async with Session() as s:
                again = await alias_store.plan_aliases(s)
            assert not [
                link for link in (*again.added, *again.removed) if link.alias_id in ns.entity_ids
            ]
        finally:
            async with Session() as s:
                await s.execute(delete(TechItem).where(TechItem.id.in_(items)))
                await s.commit()


async def test_write_plan_made_before_a_branch_report_keeps_the_page() -> None:
    from argos.brain.tech_classify import AssignPlan, ProfileWrite
    from argos.brain.tech_classify_store import write_plan
    from argos.models.technology_profile import TechVerdict

    async with _seeded() as (Session, ns):
        plan = AssignPlan(  # 신고 전에 세운 계획: 기술 아님 + 배정 해제
            run_id=uuid.uuid4(),
            profiles=(
                ProfileWrite(
                    ns.tech, "k", "d", TechVerdict.NOT_TECHNOLOGY, not_tech_reason="LLM"
                ),
            ),
            assignments=(),
            unassign=((ns.tech, "d"),),
        )
        await _report(Session, ns.tech, ns.b)
        profile, row = await _profile(Session, ns.tech), await _row(Session, ns.tech)
        async with Session() as s:
            assert await write_plan(s, plan) == 0
            await s.commit()
        assert await _profile(Session, ns.tech) == profile
        assert await _row(Session, ns.tech) == row


async def test_undone_detach_with_manual_assignment_does_not_take_over_the_canonical() -> None:
    from sqlalchemy import update

    from argos.brain import alias_store
    from argos.models.entity import Entity
    from argos.models.role_assignment import RoleAssignment

    async with _seeded() as (Session, ns):
        key, spaced = f"zzarg{ns.sfx}hug face", f"zzarg{ns.sfx}hugface"
        async with Session() as s:
            await s.execute(
                update(Entity).where(Entity.id == ns.tech).values(name=key, normalized_key=key)
            )
            await s.execute(
                update(Entity)
                .where(Entity.id == ns.alias)
                .values(name=spaced, normalized_key=spaced)
            )
            await s.commit()
        await _prepare_alias(Session, ns)  # Spacing 별칭 + 프로필 + 배정
        async with Session() as s:
            await s.execute(
                update(RoleAssignment)
                .where(RoleAssignment.entity_id == ns.alias)
                .values(source=AssignmentSource.MANUAL)
            )
            await s.commit()
        await _undo(Session, await _merged(Session, ns.tech, ns.alias))
        assert (await _row(Session, ns.alias))[1] == AssignmentSource.MANUAL
        async with Session() as s:
            plan = await alias_store.plan_aliases(s)
        assert not [
            link for link in (*plan.added, *plan.removed) if link.alias_id in ns.entity_ids
        ]
