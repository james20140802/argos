"""ARG-345 — 신고 기록·끊은 쌍·기술 아님 고정 ORM 모델 (DB 불필요)."""
from __future__ import annotations

import pytest
from sqlalchemy import CheckConstraint, UniqueConstraint

from argos.models import (
    ClassificationReport,
    Entity,
    EntityPairBlock,
    NotTechnologyPin,
    PairBlockKind,
    ReportKind,
    TechEvent,
)

_REPORT = ClassificationReport.__table__
_BLOCK = EntityPairBlock.__table__
_PIN = NotTechnologyPin.__table__


def _fk(column):
    (fk,) = column.foreign_keys
    return fk.column.table.name, fk.ondelete


def test_report_kinds_cover_the_five_menu_items():
    expected = ["WrongBranch", "NotSimilar", "NotTechnology", "WronglyMerged", "MixedEvent"]
    assert [k.value for k in ReportKind] == expected
    assert list(_REPORT.c.kind.type.enums) == expected
    assert _REPORT.c.kind.type.name == "classification_report_kind"


def test_report_survives_target_deletion_with_its_name():
    # 2026-12-25 결정: 대상이 지워져도 기록은 남고 이름은 기록 안에 있다.
    assert _fk(_REPORT.c.entity_id) == ("entities", "SET NULL")
    assert _fk(_REPORT.c.other_entity_id) == ("entities", "SET NULL")
    assert _fk(_REPORT.c.event_id) == ("tech_events", "SET NULL")
    for name in ("entity_id", "other_entity_id", "event_id"):
        assert _REPORT.c[name].nullable is True, name
    assert _REPORT.c.target_name.nullable is False
    # 이름·제목이 잘리지 않아야 한다.
    assert _REPORT.c.target_name.type.length >= Entity.__table__.c.name.type.length
    assert _REPORT.c.target_name.type.length >= TechEvent.__table__.c.title.type.length


def test_report_keeps_states_and_revert_mark():
    for name in ("before", "after", "reported_at"):
        assert _REPORT.c[name].nullable is False, name
    assert _REPORT.c.reverted_at.nullable is True


def test_only_open_mixed_event_reports_are_unique_per_event():
    (index,) = [i for i in _REPORT.indexes if i.unique]
    assert [c.name for c in index.columns] == ["event_id"]
    assert str(index.dialect_options["postgresql"]["where"]) == (
        "kind = 'MixedEvent' AND reverted_at IS NULL"
    )


def test_pair_block_is_one_unordered_pair_per_kind():
    assert [k.value for k in PairBlockKind] == ["NotSimilar", "NotAlias"]
    (unique,) = [c for c in _BLOCK.constraints if isinstance(c, UniqueConstraint)]
    assert [c.name for c in unique.columns] == ["low_entity_id", "high_entity_id", "kind"]
    (check,) = [c for c in _BLOCK.constraints if isinstance(c, CheckConstraint)]
    assert str(check.sqltext) == "low_entity_id < high_entity_id"
    for name in ("low_entity_id", "high_entity_id"):
        assert _BLOCK.c[name].nullable is False, name
        assert _fk(_BLOCK.c[name]) == ("entities", "CASCADE")


def test_pin_is_one_row_per_name():
    assert _PIN.c.entity_id.unique is True
    assert _PIN.c.entity_id.nullable is False
    assert _fk(_PIN.c.entity_id) == ("entities", "CASCADE")


@pytest.mark.parametrize("model", [Entity, TechEvent])
def test_targets_do_not_know_the_report_tables(model):
    # 관계를 달면 이름·사건을 지우는 기존 코드가 새 표를 건드리고, 표가 없는 DB에서 깨진다.
    targets = {rel.mapper.class_ for rel in model.__mapper__.relationships}
    assert not targets & {ClassificationReport, EntityPairBlock, NotTechnologyPin}
