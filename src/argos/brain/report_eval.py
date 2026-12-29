"""신고를 정답으로 자동 분류를 채점한다 — 순수 함수 (ARG-351).

갈래 정답은 이름마다 마지막으로 유효한 "분류가 틀렸어요"이고, 판정 정답은 "이건 기술이
아니에요"다. 다시 계산한 ``AssignPlan``은 읽기만 하며 쓰지 않는다.
"""
from __future__ import annotations

import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Collection, Mapping, Sequence

from argos.brain.tech_classify import AssignPlan
from argos.models.classification_report import ReportKind
from argos.models.technology_profile import TechVerdict

# 채점에서 뺀 이유.
DELETED = "이름이 지워짐"
MERGED = "다른 이름에 합쳐짐"
NO_DOCUMENTS = "문서 없음"
NO_TREE = "확정된 갈래 없음"
BRANCH_GONE = "고른 갈래가 지워짐"
MODEL_FAILED = "모델 실패"

NONE_LABEL = "해당 없음"
NOT_TECH_LABEL = "기술 아님"


@dataclass(frozen=True)
class Truth:
    entity_id: uuid.UUID | None
    name: str
    branch_id: str | None = None  # 갈래 정답. None = "해당 없음"


@dataclass(frozen=True)
class Scored:
    name: str
    correct: bool
    reported: str
    auto: str


@dataclass
class EvalResult:
    branch: list[Scored] = field(default_factory=list)
    not_tech: list[Scored] = field(default_factory=list)
    excluded: Counter = field(default_factory=Counter)


def _order(report: Any) -> tuple[Any, Any]:
    return report.reported_at, report.created_at


def _latest(reports: Sequence[Any], kind: ReportKind) -> dict[Any, Any]:
    """대상별 마지막 유효 신고. 지워진 이름은 남은 이름 글자로 묶는다."""
    out: dict[Any, Any] = {}
    for report in sorted(reports, key=_order):
        if report.kind == kind and report.reverted_at is None:
            out[report.entity_id or report.target_name] = report
    return out


def select_truth(reports: Sequence[Any]) -> tuple[list[Truth], list[Truth]]:
    """(갈래 정답, '기술 아님' 정답). 뒤에 '기술 아님'이 온 갈래 신고는 뺀다."""
    not_tech = _latest(reports, ReportKind.NOT_TECHNOLOGY)
    branch = [
        Truth(r.entity_id, r.target_name, r.after.get("branch_id"))
        for key, r in _latest(reports, ReportKind.WRONG_BRANCH).items()
        if key not in not_tech or _order(not_tech[key]) <= _order(r)
    ]
    return branch, [Truth(r.entity_id, r.target_name) for r in not_tech.values()]


def filter_truth(
    truths: Sequence[Truth],
    *,
    alias_ids: Collection[Any],
    row_ids: Collection[Any],
    leaf_ids: Collection[str] | None,
) -> tuple[list[Truth], Counter]:
    """채점할 수 있는 정답과, 뺀 이유별 수. ``leaf_ids=None``이면 갈래를 보지 않는다."""
    kept: list[Truth] = []
    excluded: Counter = Counter()
    for t in truths:
        if t.entity_id is None:
            excluded[DELETED] += 1
        elif t.entity_id in alias_ids:
            excluded[MERGED] += 1
        elif t.entity_id not in row_ids:
            excluded[NO_DOCUMENTS] += 1
        elif leaf_ids is not None and not leaf_ids:
            excluded[NO_TREE] += 1
        elif leaf_ids is not None and t.branch_id is not None and t.branch_id not in leaf_ids:
            excluded[BRANCH_GONE] += 1
        else:
            kept.append(t)
    return kept, excluded


def score(
    branch: Sequence[Truth],
    not_tech: Sequence[Truth],
    plan: AssignPlan,
    paths: Mapping[str, str],
) -> EvalResult:
    """``paths``: 아래 갈래 id -> "위 > 아래". 모델이 답을 못 낸 이름은 뺀 수에 넣는다."""
    result = EvalResult()
    assigned = {a.entity_id: a for a in plan.assignments}
    screened = {entity_id for entity_id, _name in plan.unassign}
    verdicts = {p.entity_id: p.verdict for p in plan.profiles}

    for t in branch:
        reported = NONE_LABEL if t.branch_id is None else paths[t.branch_id]
        if t.entity_id in screened:
            result.branch.append(Scored(t.name, False, reported, NOT_TECH_LABEL))
        elif t.entity_id in assigned:
            got = assigned[t.entity_id]
            result.branch.append(
                Scored(t.name, got.branch_id == t.branch_id, reported, got.leaf_path or "미분류")
            )
        else:
            result.excluded[MODEL_FAILED] += 1

    labels = {
        TechVerdict.NOT_TECHNOLOGY: NOT_TECH_LABEL,
        TechVerdict.TECHNOLOGY: "기술",
        TechVerdict.INSUFFICIENT: "근거 부족",
    }
    for t in not_tech:
        verdict = verdicts.get(t.entity_id)
        if verdict is None:
            result.excluded[MODEL_FAILED] += 1
            continue
        result.not_tech.append(
            Scored(t.name, verdict == TechVerdict.NOT_TECHNOLOGY, NOT_TECH_LABEL, labels[verdict])
        )
    return result
