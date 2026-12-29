"""ARG-351: ``argos reports`` 목록과 ``--eval`` 채점."""
from __future__ import annotations

import shlex
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from argos import cli, reports_cli
from argos.config import settings
from argos.models.classification_report import ReportKind
from argos.services import report_query
from tests.conftest import db_reachable as _db_reachable

_DB_URL: str = settings.database_url
needs_db = pytest.mark.skipif(
    not _db_reachable(_DB_URL),
    reason="pgvector DB not reachable — skipping ARG-351 DB-backed tests",
)

AT = datetime(2026, 4, 5, 12, tzinfo=timezone.utc)
EVENT_ID, GONE_ID = uuid.uuid4(), uuid.uuid4()


class _Session:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _rep(kind, target, **kw):
    base = dict(
        kind=kind, target_name=target, other_name=None, before={}, after={},
        event_id=None, entity_id=uuid.uuid4(), reported_at=AT, reverted_at=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def listing(monkeypatch):
    state = SimpleNamespace(reports=[], spans={}, table=True)

    async def exists(_s):
        return state.table

    async def load(_s):
        return state.reports

    async def spans(_s, ids):
        return {i: state.spans[i] for i in ids if i in state.spans}

    monkeypatch.setattr(reports_cli, "AsyncSessionLocal", _Session)
    monkeypatch.setattr(report_query, "reports_table_exists", exists)
    monkeypatch.setattr(report_query, "load_reports", load)
    monkeypatch.setattr(report_query, "event_spans", spans)
    return state


def _run(*argv: str) -> int:
    return reports_cli.run(cli._build_parser().parse_args(["reports", *argv]))


def test_list_shows_every_kind_with_target_date_and_reverted(listing, capsys):
    listing.reports = [
        _rep(
            ReportKind.WRONG_BRANCH, "vLLM",
            before={"assignment": {"branch_id": "a", "branch_name": "학습", "unclassified_reason": None}},
            after={"branch_id": "b", "branch_name": "서빙"},
        ),
        _rep(
            ReportKind.WRONG_BRANCH, "MCP", reverted_at=AT,
            before={"assignment": None}, after={"branch_id": None, "branch_name": None},
        ),
        _rep(ReportKind.NOT_SIMILAR, "Qdrant", other_name="Redis"),
        _rep(ReportKind.NOT_TECHNOLOGY, "OpenAI"),
        _rep(ReportKind.WRONGLY_MERGED, "Claude", other_name="Claude Code"),
        _rep(ReportKind.WRONGLY_MERGED, "Rust"),
    ]
    assert _run() == 0
    day = AT.astimezone().date().isoformat()
    assert capsys.readouterr().out.splitlines() == [
        f"{day}  분류가 틀렸어요  vLLM: 학습 → 서빙",
        f"{day}  분류가 틀렸어요  MCP: 배정 없음 → 해당 없음 (되돌림)",
        f"{day}  이건 비슷하지 않아요  Qdrant: 상대 Redis",
        f"{day}  이건 기술이 아니에요  OpenAI",
        f"{day}  다른 기술이 하나로 합쳐졌어요  Claude: 뗀 이름 Claude Code",
        f"{day}  다른 기술이 하나로 합쳐졌어요  Rust: 기록만",
    ]


def test_mixed_event_line_has_title_date_and_correct_events_period(listing, capsys):
    listing.reports = [_rep(ReportKind.MIXED_EVENT, "옛 제목", event_id=EVENT_ID)]
    listing.spans = {
        EVENT_ID: report_query.EventSpan(
            title="살아남은 제목", date=date(2026, 3, 10), start=date(2026, 3, 8), end=date(2026, 3, 14)
        )
    }
    assert _run() == 0
    first, second = capsys.readouterr().out.splitlines()
    assert first.endswith("이 사건에 다른 소식이 섞였어요  살아남은 제목")  # 합쳐진 사건은 살아남은 쪽
    assert "2026-03-10" in second
    command = second.split("교정: ", 1)[1]
    args = cli._build_parser().parse_args(shlex.split(command)[1:])
    assert args.command == "correct-events"
    start, end = cli._resolve_period(args)
    for moment in (
        datetime(2026, 3, 8, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 3, 10, 12, tzinfo=timezone.utc),
        datetime(2026, 3, 14, 23, 59, 59, tzinfo=timezone.utc),
    ):
        assert start <= moment <= end


def test_deleted_target_still_listed_by_name(listing, capsys):
    listing.reports = [
        _rep(ReportKind.MIXED_EVENT, "지워진 사건", event_id=None, entity_id=None),
        _rep(ReportKind.NOT_TECHNOLOGY, "지워진 이름", entity_id=None),
    ]
    assert _run() == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].endswith("지워진 사건") and lines[1].endswith("지워진 이름")


@pytest.mark.parametrize("argv", [(), ("--eval",)])
def test_no_reports_prints_one_line_and_exits_zero(listing, capsys, argv, monkeypatch):
    async def execute(self, _stmt):
        return None

    monkeypatch.setattr(_Session, "execute", execute, raising=False)
    assert _run(*argv) == 0
    assert capsys.readouterr().out == "신고 없음\n"


@pytest.mark.parametrize("argv", [(), ("--eval",)])
def test_missing_table_message(listing, capsys, argv, monkeypatch):
    async def execute(self, _stmt):
        return None

    monkeypatch.setattr(_Session, "execute", execute, raising=False)
    listing.table = False
    assert _run(*argv) == 1
    assert "alembic upgrade head" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "expected"), [(["reports"], None), (["reports", "--eval"], "reports eval")]
)
def test_model_turn_only_for_eval(argv, expected):
    assert cli._model_turn_job(cli._build_parser().parse_args(argv)) == expected


def test_main_dispatches_reports(listing, capsys):
    assert cli.main(["reports"]) == 0
    assert capsys.readouterr().out == "신고 없음\n"


# --- 채점: 실제 DB + 가짜 LLM ------------------------------------------------


class _LLM:
    """설명은 'company'가 든 이름만 기술 아님, 배정은 이름이 'B …'인 갈래를 고른다."""

    def __init__(self, leaf_name: str) -> None:
        self.leaf_name = leaf_name
        self.prompts: list[str] = []

    async def query_json(self, prompt: str) -> str:
        raise NotImplementedError

    async def unload(self, _size: str) -> None:
        return None


@asynccontextmanager
async def _seeded():
    from sqlalchemy import delete
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    from argos.models.classification_report import ClassificationReport
    from argos.models.document_entity import DocumentEntity
    from argos.models.entity import Entity
    from argos.models.role_assignment import AssignmentSource, RoleAssignment
    from argos.models.role_branch import RoleBranch
    from argos.models.tech_item import CategoryType, TechItem
    from argos.models.technology_profile import TechnologyProfile, TechVerdict

    engine = create_async_engine(_DB_URL, poolclass=NullPool)
    Session = async_sessionmaker(bind=engine, expire_on_commit=False)
    sfx = uuid.uuid4().hex[:8]
    ns = type("NS", (), {})()
    ids: dict[str, list] = {"entity": [], "branch": [], "item": [], "report": []}
    try:
        async with Session() as s:
            top = RoleBranch(name=f"zzarg351 위 {sfx}", description="위")
            s.add(top)
            await s.flush()
            a, b = (
                RoleBranch(name=f"zzarg351 {n} {sfx}", description=n, parent_id=top.id)
                for n in ("A", "B")
            )
            s.add_all([a, b])
            await s.flush()
            ids["branch"] += [a.id, b.id, top.id]
            tool, firm = (
                Entity(name=f"zzarg351{n}{sfx}", normalized_key=f"zzarg351{n}{sfx}")
                for n in ("tool", "firm")
            )
            s.add_all([tool, firm])
            await s.flush()
            ids["entity"] += [tool.id, firm.id]
            for n in range(4):
                item = TechItem(
                    title=f"zzarg351 doc {sfx} {n}",
                    source_url=f"https://e.example/zzarg351/{uuid.uuid4()}",
                    raw_content=(
                        f"{tool.name} is a fast runtime for serving models in setup {n}. "
                        f"Teams use {tool.name} and {firm.name} together in production {n}. "
                        f"The {firm.name} release improves {tool.name} throughput by {n} percent."
                    ),
                    category=CategoryType.MAINSTREAM,
                )
                s.add(item)
                await s.flush()
                ids["item"].append(item.id)
                s.add(DocumentEntity(tech_item_id=item.id, entity_id=tool.id))
                s.add(DocumentEntity(tech_item_id=item.id, entity_id=firm.id))
            s.add(
                TechnologyProfile(
                    entity_id=tool.id, verdict=TechVerdict.TECHNOLOGY, role_en="a runtime",
                    description="설명", described_doc_count=4,
                )
            )
            s.add(
                TechnologyProfile(
                    entity_id=firm.id, verdict=TechVerdict.NOT_TECHNOLOGY,
                    not_tech_reason="Reported", described_doc_count=4,
                )
            )
            s.add(
                RoleAssignment(
                    entity_id=tool.id, branch_id=a.id, source=AssignmentSource.MANUAL,
                    evidence={}, assigned_at=AT,
                )
            )
            reports = [
                ClassificationReport(
                    kind=ReportKind.WRONG_BRANCH, entity_id=tool.id, target_name=tool.name,
                    before={}, after={"branch_id": str(a.id)}, reported_at=AT,
                ),
                ClassificationReport(
                    kind=ReportKind.NOT_TECHNOLOGY, entity_id=firm.id, target_name=firm.name,
                    before={}, after={"verdict": "NotTechnology"}, reported_at=AT,
                ),
            ]
            s.add_all(reports)
            await s.commit()
            ids["report"] += [r.id for r in reports]
        ns.tool, ns.firm, ns.a, ns.b = tool, firm, a, b
        ns.report_ids, ns.entity_ids = set(ids["report"]), ids["entity"]
        yield Session, ns
    finally:
        async with Session() as s:
            await s.execute(
                delete(ClassificationReport).where(ClassificationReport.id.in_(ids["report"]))
            )
            await s.execute(delete(TechItem).where(TechItem.id.in_(ids["item"])))
            await s.execute(delete(Entity).where(Entity.id.in_(ids["entity"])))
            for branch_id in ids["branch"]:
                await s.execute(delete(RoleBranch).where(RoleBranch.id == branch_id))
            await s.commit()
        await engine.dispose()


async def _snapshot(Session, entity_ids):
    from sqlalchemy import select

    from argos.models.role_assignment import RoleAssignment
    from argos.models.technology_profile import TechnologyProfile

    out = []
    async with Session() as s:
        for model in (RoleAssignment, TechnologyProfile):
            rows = await s.execute(
                select(model.__table__)
                .where(model.entity_id.in_(entity_ids))
                .order_by(model.entity_id)
            )
            out.append([tuple(r) for r in rows])
    return out


@needs_db
@pytest.mark.asyncio
async def test_eval_prints_totals_and_changes_nothing(monkeypatch, capsys):
    """자동 결과: tool -> B 갈래(신고는 A), firm -> 기술 아님."""
    from sqlalchemy import event

    from argos.brain import llm_client, taxonomy_draft

    real_load = report_query.load_reports
    calls: list[dict] = []

    async with _seeded() as (Session, ns):
        statements: list[str] = []
        engine = Session.kw["bind"]
        prompts: list[str] = []

        class LLM(_LLM):
            async def query(self, prompt: str) -> str:
                prompts.append(prompt)
                if "Pick the single" not in prompt and ns.firm.name in prompt.split("\n")[0]:
                    return '{"is_technology": false, "not_tech_kind": "company"}'
                for line in prompt.splitlines():
                    head, _, rest = line.partition(". ")
                    if head.isdigit() and ns.b.name in rest:
                        return f'{{"leaf_index": {head}, "reason": "r"}}'
                return '{"is_technology": true, "enough": true, "one_liner": "x"}'

        async def fake_query(llm, prompt, cfg, deadline=None):
            return await llm.query(prompt)

        async def load(s):
            return [r for r in await real_load(s) if r.id in ns.report_ids]

        async def unload():
            return None

        from argos.brain import tech_classify

        real_build = tech_classify.build_plan

        async def spy_build(*args, **kwargs):
            calls.append(dict(kwargs["current"]))
            return await real_build(*args, **kwargs)

        monkeypatch.setattr(settings.user.taxonomy, "external_enabled", False)
        monkeypatch.setattr(llm_client, "get_taxonomy_llm_client", lambda: LLM(ns.b.name))
        monkeypatch.setattr(taxonomy_draft, "_unload_resident_models", unload)
        monkeypatch.setattr(tech_classify, "_query", fake_query)
        monkeypatch.setattr(tech_classify, "build_plan", spy_build)
        monkeypatch.setattr(report_query, "load_reports", load)
        monkeypatch.setattr(reports_cli, "AsyncSessionLocal", Session)

        before = await _snapshot(Session, ns.entity_ids)

        def record(_conn, _cursor, statement, *_a):
            statements.append(statement)

        event.listen(engine.sync_engine, "before_cursor_execute", record)
        try:
            args = cli._build_parser().parse_args(["reports", "--eval"])
            assert await reports_cli._eval(args) == 0
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", record)
        assert await _snapshot(Session, ns.entity_ids) == before

        out = capsys.readouterr().out
        assert f"틀림  {ns.tool.name}: 신고 zzarg351 위" in out
        assert f"> {ns.a.name} / 자동 " in out and f"> {ns.b.name}\n" in out
        assert f"맞음  {ns.firm.name}: 신고 기술 아님 / 자동 기술 아님" in out
        assert "갈래: 대상 1개, 맞음 0개 (0%)" in out
        assert "기술 아님: 대상 1개, 맞음 1개 (100%)" in out

        assert statements[0] == "SET TRANSACTION READ ONLY"
        assert not [s for s in statements if s.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE"))]
        # 고친 갈래는 계획에 넘긴 current에도, 배정 프롬프트에도 새지 않는다.
        (current,) = calls
        assert ns.tool.normalized_key not in current
        assert ns.firm.normalized_key not in current
        assert not [p for p in prompts if 'currently in "zzarg351 위' in p]


def test_list_folds_newlines_in_names_and_titles(listing, capsys):
    listing.reports = [
        _rep(ReportKind.NOT_SIMILAR, "Qd\nrant", other_name="Re \t dis"),
        _rep(
            ReportKind.WRONG_BRANCH, "vLLM",
            before={"assignment": {"branch_name": "학\n습"}}, after={"branch_name": "서\r\n빙"},
        ),
        _rep(ReportKind.MIXED_EVENT, "옛", event_id=EVENT_ID),
    ]
    listing.spans = {
        EVENT_ID: report_query.EventSpan(
            title="두 줄\n제목", date=date(2026, 3, 10), start=date(2026, 3, 8), end=date(2026, 3, 14)
        )
    }
    assert _run() == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4
    assert lines[0].endswith("Qd rant: 상대 Re dis")
    assert lines[1].endswith("vLLM: 학 습 → 서 빙")
    assert lines[2].endswith("두 줄 제목")


def test_eval_row_is_one_line():
    from argos.brain.report_eval import Scored

    row = reports_cli._score_line(Scored("v\nLLM", False, "위 >\n아래", "기술  아님"))
    assert row == "틀림  v LLM: 신고 위 > 아래 / 자동 기술 아님"


@needs_db
@pytest.mark.asyncio
async def test_eval_fails_when_the_model_answers_nothing(monkeypatch, capsys):
    from argos.brain import llm_client, taxonomy_draft, tech_classify

    real_load = report_query.load_reports
    async with _seeded() as (Session, ns):
        async def load(s):
            return [r for r in await real_load(s) if r.id in ns.report_ids]

        async def down(llm, prompt, cfg):
            raise RuntimeError("model down")

        async def unload():
            return None

        monkeypatch.setattr(settings.user.taxonomy, "external_enabled", False)
        monkeypatch.setattr(llm_client, "get_taxonomy_llm_client", lambda: _LLM(ns.b.name))
        monkeypatch.setattr(taxonomy_draft, "_unload_resident_models", unload)
        monkeypatch.setattr(tech_classify, "_query", down)
        monkeypatch.setattr(report_query, "load_reports", load)
        monkeypatch.setattr(reports_cli, "AsyncSessionLocal", Session)

        args = cli._build_parser().parse_args(["reports", "--eval"])
        assert await reports_cli._eval(args) == 1
        out = capsys.readouterr().out
        assert "모델이 답하지 못해 채점하지 못했습니다" in out
        assert "채점할 신고 없음" not in out
