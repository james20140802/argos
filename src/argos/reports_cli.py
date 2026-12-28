"""``argos reports`` — 신고 목록과 신고 기반 채점 (ARG-351).

둘 다 읽기만 한다. ``--eval``은 신고한 이름만 자동 배정을 다시 계산해(LLM) 신고와
맞춰 보고, 결과는 화면에만 찍는다.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import replace
from typing import Any

from sqlalchemy import text

from argos import taxonomy_cli
from argos.database import AsyncSessionLocal
from argos.models.classification_report import ReportKind
from argos.services import report_query

EXIT_OK = 0
EXIT_GENERIC = 1

_NO_TABLE = "❌ 신고 테이블이 없습니다 — `uv run alembic upgrade head`를 먼저 실행하세요."
_EMPTY = "신고 없음"

# 화면 메뉴의 문구 그대로.
_LABELS = {
    ReportKind.WRONG_BRANCH: "분류가 틀렸어요",
    ReportKind.NOT_SIMILAR: "이건 비슷하지 않아요",
    ReportKind.NOT_TECHNOLOGY: "이건 기술이 아니에요",
    ReportKind.WRONGLY_MERGED: "다른 기술이 하나로 합쳐졌어요",
    ReportKind.MIXED_EVENT: "이 사건에 다른 소식이 섞였어요",
}


def register(sub: argparse._SubParsersAction, common: argparse.ArgumentParser) -> None:
    """``argos reports`` 파서를 등록한다."""
    p = sub.add_parser(
        "reports",
        help="List reports made from the web menus, or score auto classification against them",
        parents=[common],
        description="화면 메뉴로 한 신고를 보거나(--eval 없이) 자동 분류를 채점한다. 저장은 하지 않는다.",
    )
    p.add_argument(
        "--eval",
        action="store_true",
        help="신고한 이름만 자동 배정을 다시 계산해 채점 (LLM 사용, DB 미기록)",
    )


def run(args: argparse.Namespace) -> int:
    return asyncio.run(_eval(args) if args.eval else _list())


def _one_line(value: Any) -> str:
    """이름·제목의 줄바꿈과 겹친 공백을 접는다."""
    return " ".join(str(value).split())


def _score_line(s: Any) -> str:
    mark = "맞음" if s.correct else "틀림"
    return f"{mark}  " + _one_line(f"{s.name}: 신고 {s.reported} / 자동 {s.auto}")


def _old_branch(before: dict[str, Any]) -> str:
    previous = before.get("assignment")
    if previous is None:
        return "배정 없음"
    if previous.get("branch_name"):
        return previous["branch_name"]
    from argos.services.classification_report import REPORTED_NONE

    return "해당 없음" if previous.get("unclassified_reason") == REPORTED_NONE else "미분류"


def _line(report: Any, target: str) -> str:
    target = _one_line(target)
    detail = ""
    if report.kind == ReportKind.WRONG_BRANCH:
        new = report.after.get("branch_name") or "해당 없음"
        detail = f": {_one_line(_old_branch(report.before))} → {_one_line(new)}"
    elif report.kind == ReportKind.NOT_SIMILAR:
        detail = f": 상대 {_one_line(report.other_name)}"
    elif report.kind == ReportKind.WRONGLY_MERGED:
        other = report.other_name
        detail = f": 뗀 이름 {_one_line(other)}" if other else ": 기록만"
    reverted = " (되돌림)" if report.reverted_at is not None else ""
    day = report.reported_at.astimezone().date().isoformat()
    return f"{day}  {_LABELS[report.kind]}  {target}{detail}{reverted}"


async def _list() -> int:
    async with AsyncSessionLocal() as session:
        if not await report_query.reports_table_exists(session):
            print(_NO_TABLE)
            return EXIT_GENERIC
        reports = await report_query.load_reports(session)
        spans = await report_query.event_spans(
            session, [r.event_id for r in reports if r.event_id is not None]
        )
    if not reports:
        print(_EMPTY)
        return EXIT_OK
    for report in reports:
        span = spans.get(report.event_id)
        print(_line(report, span.title if span else report.target_name))
        if span:
            print(
                f"            {span.date}  교정: argos correct-events "
                f"--from {span.start} --to {span.end}"
            )
    return EXIT_OK


async def _eval(args: argparse.Namespace) -> int:
    from argos.brain import report_eval, taxonomy_store, tech_classify_store
    from argos.brain.tech_classify import leaves_of

    async with AsyncSessionLocal() as session:
        # 트랜잭션의 첫 문장이어야 한다.
        await session.execute(text("SET TRANSACTION READ ONLY"))
        if not await report_query.reports_table_exists(session):
            print(_NO_TABLE)
            return EXIT_GENERIC
        reports = await report_query.load_reports(session)
        if not reports:
            print(_EMPTY)
            return EXIT_OK
        branch, not_tech = report_eval.select_truth(reports)
        excluded: Counter = Counter()
        paths: dict[str, str] = {}
        selected: dict[Any, Any] = {}
        inputs: list = []
        current: dict[str, str | None] = {}
        tree = ()
        if branch or not_tech:
            tree = await taxonomy_store.load_confirmed(session) or ()
            paths = {leaf.branch_id: leaf.path for leaf in leaves_of(tree)}
            rows = await tech_classify_store.load_name_rows(session)
            by_id = {r.entity_id: r for r in rows}
            aliases = await report_query.alias_ids(session)
            branch, dropped = report_eval.filter_truth(
                branch, alias_ids=aliases, row_ids=by_id, leaf_ids=set(paths)
            )
            excluded += dropped
            not_tech, dropped = report_eval.filter_truth(
                not_tech, alias_ids=aliases, row_ids=by_id, leaf_ids=None
            )
            excluded += dropped
            # 배치 대상 고르기(select_targets)를 거치지 않는다 — 신고한 이름은 Manual이거나
            # 고정돼 있다. 판정 채점은 지금 프로필(=신고한 답)을 지우고 설명부터 다시 한다.
            judged = {t.entity_id for t in not_tech}
            rows = [replace(r, profile=None) if r.entity_id in judged else r for r in rows]
            by_id = {r.entity_id: r for r in rows}
            selected = {t.entity_id: (by_id[t.entity_id], False) for t in branch}
            selected.update({eid: (by_id[eid], True) for eid in judged})
        if selected:
            print(f"신고한 이름 {len(selected)}개를 다시 계산 중 (LLM, 한 번에 하나)…")
            inputs = await taxonomy_cli._collect_inputs(session, list(selected.values()), rows)
            if tree:
                current = await tech_classify_store.current_assignments(session, tree)
            # 사람이 고친 답이 증거로 새지 않게.
            for row, _describe in selected.values():
                current.pop(row.key, None)
        await session.rollback()

    if not selected:
        _print_excluded(excluded)
        print("채점할 신고 없음")
        return EXIT_OK
    plan = await taxonomy_cli._make_plan(tree, inputs, current)
    result = report_eval.score(branch, not_tech, plan, paths)
    for s in [*result.branch, *result.not_tech]:
        print(_score_line(s))
    _print_excluded(excluded + result.excluded)
    for label, scored in (("갈래", result.branch), ("기술 아님", result.not_tech)):
        if scored:
            hits = sum(s.correct for s in scored)
            print(f"{label}: 대상 {len(scored)}개, 맞음 {hits}개 ({hits / len(scored):.0%})")
    if not result.branch and not result.not_tech:
        # 대상은 있었는데 하나도 못 냈다 — 모델이 내려간 경우다.
        print("모델이 답하지 못해 채점하지 못했습니다")
        return EXIT_GENERIC
    return EXIT_OK


def _print_excluded(excluded: Counter) -> None:
    if excluded:
        print("채점에서 뺌: " + ", ".join(f"{reason} {n}" for reason, n in excluded.items()))
