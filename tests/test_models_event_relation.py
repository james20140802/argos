"""ARG-340 — event_relations ORM 모델 (DB 불필요)."""
from __future__ import annotations

from sqlalchemy import CheckConstraint, UniqueConstraint

from argos.models import EventRelation, RelationVerdict, TechEvent


def _table():
    return EventRelation.__table__


def test_verdict_values_are_pascal_case_and_only_two():
    assert [v.value for v in RelationVerdict] == ["Follows", "NotFollows"]
    column = _table().c.verdict
    assert list(column.type.enums) == ["Follows", "NotFollows"]
    assert column.type.name == "event_relation_verdict"
    assert column.nullable is False


def test_columns_match_parent_decision():
    expected = {
        "id", "created_at", "updated_at",
        "from_event_id", "to_event_id", "verdict", "reasoning",
        "model", "prompt_version", "input_sha",
    }
    assert set(_table().c.keys()) == expected


def test_both_events_cascade_on_delete():
    for name in ("from_event_id", "to_event_id"):
        column = _table().c[name]
        assert column.nullable is False, name
        (fk,) = column.foreign_keys
        assert fk.column.table.name == "tech_events", name
        assert fk.ondelete == "CASCADE", name


def test_one_row_per_ordered_pair():
    uniques = [c for c in _table().constraints if isinstance(c, UniqueConstraint)]
    assert [tuple(col.name for col in c.columns) for c in uniques] == [
        ("from_event_id", "to_event_id")
    ]


def test_self_relation_is_rejected_by_check():
    checks = [c for c in _table().constraints if isinstance(c, CheckConstraint)]
    assert [str(c.sqltext) for c in checks] == ["from_event_id <> to_event_id"]


def test_rejudge_keys_are_required():
    # 다시 물을지 정하는 세 값이 비어 있으면 캐시 비교가 성립하지 않는다.
    for name in ("model", "prompt_version", "input_sha"):
        assert _table().c[name].nullable is False, name
    assert _table().c.reasoning.nullable is True


def test_tech_event_has_no_relationship_to_relations():
    # 관계를 달면 사건을 지우거나 합치는 기존 코드가 이 표를 건드리게 된다.
    # 표가 없는 DB에서도 기존 명령이 그대로 돌려면 사건 쪽에서는 이 표를 몰라야 한다.
    targets = {rel.mapper.class_ for rel in TechEvent.__mapper__.relationships}
    assert EventRelation not in targets
