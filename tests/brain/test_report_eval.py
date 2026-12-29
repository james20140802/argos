"""ARG-351: 신고에서 정답 고르기·채점 (순수 함수)."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from argos.brain import report_eval as ev
from argos.brain.tech_classify import AssignFailure, AssignmentWrite, AssignPlan, ProfileWrite
from argos.models.classification_report import ReportKind
from argos.models.technology_profile import TechVerdict

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
A, B, C = (uuid.uuid4() for _ in range(3))


def _rep(kind, entity_id, minute, *, branch=None, reverted=False, name="n", created=0):
    return SimpleNamespace(
        kind=kind,
        entity_id=entity_id,
        target_name=name,
        after={"branch_id": branch} if kind == ReportKind.WRONG_BRANCH else {},
        reported_at=T0 + timedelta(minutes=minute),
        created_at=T0 + timedelta(seconds=created),
        reverted_at=T0 if reverted else None,
    )


def test_truth_uses_last_open_report_and_skips_reverted() -> None:
    wb = ReportKind.WRONG_BRANCH
    reports = [
        _rep(wb, A, 3, branch="reverted", reverted=True),
        _rep(wb, A, 2, branch="last", created=2),
        _rep(wb, A, 2, branch="earlier", created=1),  # 시각이 같으면 created_at
        _rep(wb, A, 1, branch="first"),
        _rep(wb, B, 1, branch="x", reverted=True),
        _rep(ReportKind.NOT_SIMILAR, C, 1),
    ]
    branch, not_tech = ev.select_truth(reports)
    assert [(t.entity_id, t.branch_id) for t in branch] == [(A, "last")]
    assert not_tech == []


def test_truth_skips_branch_report_followed_by_not_technology() -> None:
    wb, nt = ReportKind.WRONG_BRANCH, ReportKind.NOT_TECHNOLOGY
    reports = [
        _rep(wb, A, 1, branch="x"),
        _rep(nt, A, 2),
        _rep(wb, B, 1, branch="y"),
        _rep(nt, B, 2, reverted=True),  # 되돌린 '기술 아님'은 영향 없음
    ]
    branch, not_tech = ev.select_truth(reports)
    assert [t.entity_id for t in branch] == [B]
    assert [t.entity_id for t in not_tech] == [A]


def test_excluded_reports_are_counted_by_reason() -> None:
    truths = [
        ev.Truth(None, "지워진 1", "l1"),
        ev.Truth(A, "합쳐진", "l1"),
        ev.Truth(B, "갈래 없는", "gone"),
        ev.Truth(C, "남는", None),
        ev.Truth(uuid.uuid4(), "문서 없는", "l1"),
    ]
    kept, excluded = ev.filter_truth(
        truths, alias_ids={A}, row_ids={B, C}, leaf_ids={"l1"}
    )
    assert [t.name for t in kept] == ["남는"]
    assert excluded == {
        ev.DELETED: 1,
        ev.MERGED: 1,
        ev.BRANCH_GONE: 1,
        ev.NO_DOCUMENTS: 1,
    }
    # 확정된 갈래가 없으면 '해당 없음'도 채점하지 않는다.
    kept, excluded = ev.filter_truth(truths[3:4], alias_ids=set(), row_ids={C}, leaf_ids=set())
    assert kept == [] and excluded == {ev.NO_TREE: 1}
    # '기술 아님' 판정 채점은 갈래와 무관하다.
    kept, excluded = ev.filter_truth(
        truths[2:3], alias_ids=set(), row_ids={B}, leaf_ids=None
    )
    assert len(kept) == 1 and not excluded


def _assignment(eid, branch_id):
    return AssignmentWrite(
        entity_id=eid, key="k", display="d", branch_id=branch_id,
        leaf_path=f"위 > {branch_id}" if branch_id else None,
        unclassified_reason=None if branch_id else "NoFittingBranch", evidence={},
    )


def test_score_counts_branch_none_and_not_technology() -> None:
    ids = [uuid.uuid4() for _ in range(8)]
    hit, miss, none_ok, screened, failed, nt_hit, nt_miss, nt_failed = ids
    plan = AssignPlan(
        run_id=uuid.uuid4(),
        assignments=(
            _assignment(hit, "l1"),
            _assignment(miss, "l2"),
            _assignment(none_ok, None),
        ),
        unassign=((screened, "d"), (nt_hit, "d")),
        profiles=(
            ProfileWrite(entity_id=nt_hit, key="k", display="d", verdict=TechVerdict.NOT_TECHNOLOGY),
            ProfileWrite(entity_id=nt_miss, key="k", display="d", verdict=TechVerdict.TECHNOLOGY),
        ),
        failures=(AssignFailure("d", "d", "assign", "Timeout"),),
    )
    branch = [
        ev.Truth(hit, "hit", "l1"),
        ev.Truth(miss, "miss", "l1"),
        ev.Truth(none_ok, "none", None),
        ev.Truth(screened, "screened", None),
        ev.Truth(failed, "failed", "l1"),
    ]
    not_tech = [ev.Truth(nt_hit, "nt"), ev.Truth(nt_miss, "tech"), ev.Truth(nt_failed, "down")]
    result = ev.score(branch, not_tech, plan, {"l1": "위 > l1", "l2": "위 > l2"})

    assert [(s.name, s.correct, s.reported, s.auto) for s in result.branch] == [
        ("hit", True, "위 > l1", "위 > l1"),
        ("miss", False, "위 > l1", "위 > l2"),
        ("none", True, "해당 없음", "미분류"),
        ("screened", False, "해당 없음", "기술 아님"),
    ]
    assert [(s.name, s.correct, s.auto) for s in result.not_tech] == [
        ("nt", True, "기술 아님"),
        ("tech", False, "기술"),
    ]
    assert result.excluded == {ev.MODEL_FAILED: 2}
