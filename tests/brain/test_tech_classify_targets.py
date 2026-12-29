"""배정 대상 고르기 (ARG-313) — 순수 함수, DB 불필요."""
from __future__ import annotations

import uuid
from collections import Counter

import pytest

from argos.brain.tech_classify import (
    AssignmentWrite,
    AssignFailure,
    AssignPlan,
    ExistingProfile,
    ProfileWrite,
)
from argos.brain.tech_classify_store import (
    NameRow,
    TargetGroup,
    count_groups,
    needs_refine,
    rows_after,
    select_targets,
    spread_refine,
    target_group,
)
from argos.config import TaxonomyConfig
from argos.models.role_assignment import AssignmentSource
from argos.models.technology_profile import TechVerdict

CFG = TaxonomyConfig()


def prof(verdict=TechVerdict.TECHNOLOGY, described=4):
    return ExistingProfile(verdict, None, "k", "설명", "role", described)


def row(key, docs, profile=None, source=None):
    return NameRow(entity_id=key, key=key, name=key, doc_count=docs, profile=profile, assignment_source=source)


def test_daily_batch_picks_new_and_refine_and_orphans_only():
    rows = [
        row("new", 3),
        row("rare", 1),  # 문서 1개 — 대상 아님
        row("stable", 5, prof(described=4), AssignmentSource.AUTO),  # 그대로 둔다
        row("grown", 10, prof(described=4), AssignmentSource.AUTO),  # 2배 이상 -> 다시 설명
        row("orphan", 5, prof(described=4), None),  # 설명은 있는데 배정 행 없음 -> 배정만
        row("manual", 50, None, AssignmentSource.MANUAL),  # 사람이 고친 배정은 건드리지 않음
        row("nottech", 5, prof(TechVerdict.NOT_TECHNOLOGY, 4), None),
    ]
    got = [(r.key, d) for r, d in select_targets(rows, CFG)]
    assert got == [("orphan", False), ("new", True), ("grown", True)]


def test_all_reassigns_everything_except_manual_and_rare_names():
    rows = [
        row("stable", 5, prof(described=4), AssignmentSource.AUTO),
        row("manual", 50, None, AssignmentSource.MANUAL),
        row("rare", 1),
        row("new", 3),
    ]
    got = [(r.key, d) for r, d in select_targets(rows, CFG, all_names=True)]
    assert got == [("stable", False), ("new", True)]


def test_limit_keeps_the_most_documented():
    rows = [row(f"n{i}", i + 2) for i in range(10)]
    got = [r.key for r, _d in select_targets(rows, CFG, limit=3)]
    assert got == ["n9", "n8", "n7"]


def test_refine_rule_ratio_or_absolute_growth():
    assert needs_refine(row("a", 3), CFG)  # 설명 없음
    assert not needs_refine(row("a", 5, prof(described=4)), CFG)
    assert needs_refine(row("a", 8, prof(described=4)), CFG)  # 2배
    assert needs_refine(row("a", 25, prof(described=20)), CFG)  # +5


def _new(n, docs=2):
    return [row(f"new{i:02d}", docs) for i in range(n)]


def _refine(n, docs=500):
    return [row(f"ref{i:02d}", docs, prof(described=4), AssignmentSource.AUTO) for i in range(n)]


def _groups(rows, limit, cfg=CFG):
    return [target_group(r, d) for r, d in select_targets(rows, cfg, limit=limit)]


@pytest.mark.parametrize(
    "new, refine, limit, share, want_new, want_refine",
    [
        (50, 50, 40, 0.8, 32, 8),  # 문서 500개짜리 다시 설명이 많아도 새 이름이 먼저
        (3, 50, 40, 0.8, 3, 37),  # 남는 자리는 다시 설명에
        (50, 2, 40, 0.8, 38, 2),  # 남는 자리는 새 이름에
        (50, 50, 1, 0.8, 1, 0),
        (0, 50, 1, 0.8, 0, 1),
        (50, 50, 40, 0.5, 20, 20),
        (50, 50, 40, 1.0, 40, 0),
        (50, 50, 1, 0.1, 1, 0),  # share > 0이면 최소 1
        (50, 50, 40, 0.0, 0, 40),
    ],
)
def test_daily_limit_reserves_a_share_for_new_names(new, refine, limit, share, want_new, want_refine):
    cfg = TaxonomyConfig(new_name_share=share)
    got = _groups([*_refine(refine), *_new(new)], limit, cfg)
    assert got == [TargetGroup.NEW] * want_new + [TargetGroup.REFINE] * want_refine


def test_unassigned_counts_toward_the_new_name_quota():
    orphan = row("orphan", 2, prof(described=2), None)
    got = [r.key for r, _d in select_targets([*_refine(5), orphan], CFG, limit=2)]
    assert got == ["orphan", "ref00"]


def test_all_with_limit_keeps_pure_document_order():
    rows = [*_new(2), *_refine(2), row("manual", 900, None, AssignmentSource.MANUAL)]
    got = [r.key for r, _d in select_targets(rows, CFG, all_names=True, limit=3)]
    assert got == ["ref00", "ref01", "new00"]


def test_target_group_and_counts():
    targets = [
        (row("a", 3), True),
        (row("b", 9, prof(described=4), AssignmentSource.AUTO), True),
        (row("c", 4, prof(described=4), None), False),
        (row("d", 4, prof(described=4), AssignmentSource.AUTO), False),
    ]
    assert [target_group(r, d) for r, d in targets] == [
        TargetGroup.NEW, TargetGroup.REFINE, TargetGroup.UNASSIGNED, TargetGroup.REASSIGN,
    ]
    assert count_groups(targets) == Counter(dict.fromkeys(TargetGroup, 1))


def _profile(eid, verdict=TechVerdict.TECHNOLOGY, **kw):
    return ProfileWrite(eid, eid, eid, verdict, described_doc_count=3, **kw)


def _assignment(eid, branch="b", reason=None, evidence=None):
    return AssignmentWrite(eid, eid, eid, branch, None, reason, evidence or {})


def _after(rows, **kw):
    return rows_after(rows, AssignPlan(run_id=uuid.uuid4(), **kw))


def _pending(rows):
    return {r.key: target_group(r, d) for r, d in select_targets(rows, CFG)}


def test_rows_after_assigned_names_are_no_longer_pending():
    after = _after([row("a", 3)], profiles=(_profile("a"),), assignments=(_assignment("a"),))
    assert _pending(after) == {}


def test_rows_after_skipped_names_stay_pending():
    # 설명 단계 실패: 아무것도 안 쓴다. 배정 단계 실패(새 이름): 설명만 남는다.
    assert _pending(_after([row("a", 3)], failures=(AssignFailure("a", "A", "describe", "Timeout"),))) == {"a": TargetGroup.NEW}
    after = _after([row("a", 3)], profiles=(_profile("a"),), failures=(AssignFailure("a", "A", "assign", "Timeout"),))
    assert _pending(after) == {"a": TargetGroup.UNASSIGNED}


def test_rows_after_not_technology_is_not_pending():
    after = _after(
        [row("a", 3, prof(described=1), AssignmentSource.AUTO)],
        profiles=(_profile("a", TechVerdict.NOT_TECHNOLOGY),), unassign=(("a", "A"),),
    )
    assert after[0].assignment_source is None
    assert _pending(after) == {}


def test_rows_after_kept_description_only_advances_the_document_count():
    rows = [row("a", 9, prof(described=4), AssignmentSource.AUTO)]
    write = ProfileWrite("a", "a", "a", TechVerdict.TECHNOLOGY, described_doc_count=9,
                         keep_existing=True)
    after = _after(rows, profiles=(write,))
    assert after[0].profile == prof(described=9)
    assert _pending(after) == {}


def test_rows_after_never_touches_manual_rows():
    manual = row("m", 9, prof(described=4), AssignmentSource.MANUAL)
    after = _after(
        [manual], profiles=(_profile("m"),), assignments=(_assignment("m"),),
        unassign=(("m", "M"),),
    )
    assert after == [manual]


def test_rows_after_carries_ambiguity_like_the_loader():
    write = _assignment("a", None, "MultipleMeanings", {"meanings": ["x", "y"]})
    after = _after(
        [row("a", 3)], profiles=(_profile("a", TechVerdict.INSUFFICIENT),), assignments=(write,)
    )
    assert after[0].profile.ambiguous and after[0].profile.meanings == ("x", "y")


def test_reused_not_technology_profile_counts_as_reassign():
    rejected = row("n", 4, prof(TechVerdict.NOT_TECHNOLOGY, 4), None)
    ((got, describe),) = select_targets([rejected], CFG, all_names=True)
    assert target_group(got, describe) == TargetGroup.REASSIGN


def test_pinned_name_is_never_a_target():
    pinned = NameRow(entity_id="p", key="p", name="p", doc_count=50, pinned=True)
    assert select_targets([pinned], CFG) == []
    assert select_targets([pinned], CFG, all_names=True) == []


def test_detached_name_goes_first_and_skips_min_documents():
    detached = NameRow(entity_id="d", key="d", name="d", doc_count=1, detached=True)
    empty = NameRow(entity_id="e", key="e", name="e", doc_count=0, detached=True)
    rows = [row("big", 50), detached, empty]
    assert [r.key for r, _d in select_targets(rows, CFG)] == ["d", "big"]
    assert [r.key for r, _d in select_targets(rows, CFG, limit=1)] == ["d"]


def test_detached_name_leads_the_new_name_share_and_settles_after_writing():
    detached = NameRow(entity_id="d", key="d", name="d", doc_count=1, detached=True)
    rows = [*_new(5), *_refine(5), detached]
    assert [r.key for r, _d in select_targets(rows, CFG, limit=2)] == ["d", "new00"]
    after = _after([detached], profiles=(_profile("d"),), assignments=(_assignment("d"),))
    assert _pending(after) == {}


def _fresh(n):
    return [(r, True) for r in _new(n)]


def _again(n):
    return [(r, True) for r in _refine(n)]


def test_spread_refine_mixes_redescribes_in_proportion():
    targets = [*_fresh(160), *_again(40)]
    got = spread_refine(targets)
    assert [r.key for r, _d in got if r.profile is None] == [f"new{i:02d}" for i in range(160)]
    assert [r.key for r, _d in got if r.profile is not None] == [f"ref{i:02d}" for i in range(40)]
    assert len(got) == 200 and got[0][0].key == "new00"
    for k in range(10, 201):
        refine = sum(target_group(*rd) == TargetGroup.REFINE for rd in got[:k])
        assert abs(refine - k * 40 / 200) <= 1, k


def test_spread_refine_always_leads_with_a_new_name():
    got = spread_refine([*_fresh(1), *_again(10)])
    assert [r.key for r, _d in got] == ["new00", *(f"ref{i:02d}" for i in range(10))]


@pytest.mark.parametrize("targets", [_fresh(3), _again(3), []], ids=["new", "refine", "empty"])
def test_spread_refine_leaves_one_sided_lists_alone(targets):
    assert spread_refine(targets) == targets
