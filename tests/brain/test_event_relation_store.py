"""이어진 사건 후보 입력 조립 (ARG-341). DB 없음 — 조립은 순수, 읽기는 가짜 세션."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.sql import Select

from argos.brain import event_relation_store
from argos.brain.event_relation_candidates import eligible_pairs
from argos.brain.event_relation_store import assemble_features, load_event_features

BASE = datetime(2026, 9, 1, tzinfo=timezone.utc)
A, B = uuid.UUID(int=1), uuid.UUID(int=2)
EVENTS = [(A, "A", BASE), (B, "B", BASE + timedelta(days=3))]
EMBEDDINGS = [(A, [1.0, 0.0]), (B, [1.0, 1.0])]


def _pairs(features):
    return eligible_pairs(features, min_gap_days=1.0, lookback_days=90.0)


def _assemble(name_rows, *, common=frozenset(), events=EVENTS, embeddings=EMBEDDINGS):
    return assemble_features(events, name_rows, embeddings, common=common)


def test_common_name_only_overlap_yields_no_shared_name():
    features = _assemble(
        [
            (A, "openai", "openai"),
            (A, "sora", "sora"),
            (B, "openai", "openai"),
            (B, "codex", "codex"),
        ],
        common=frozenset({"openai"}),
    )
    assert [f.names for f in features] == [frozenset({"sora"}), frozenset({"codex"})]
    assert _pairs(features) == []


def test_alias_only_overlap_is_a_shared_name():
    features = _assemble([(A, "gpt 5", "gpt-5"), (B, "gpt-5", "gpt-5")])
    assert [f.names for f in features] == [frozenset({"gpt-5"})] * 2
    (pair,) = _pairs(features)
    assert pair.shared_names == frozenset({"gpt-5"})


@pytest.mark.parametrize("common_key", ["open ai", "openai"])
def test_alias_whose_stored_or_canonical_key_is_common_is_dropped(common_key):
    features = _assemble([(A, "open ai", "openai")], common=frozenset({common_key}))
    assert features[0].names == frozenset()


def test_event_with_no_embedded_document_has_no_centroid():
    features = _assemble([], embeddings=[(A, [1.0, 0.0]), (B, None)])
    assert [f.event_id for f in features] == [A, B]
    assert features[0].centroid == pytest.approx((1.0, 0.0))
    assert features[1].centroid is None


def test_event_with_no_names_has_empty_names():
    features = _assemble([(A, "sora", "sora")])
    assert [f.event_id for f in features] == [A, B]
    assert features[1].names == frozenset()


def test_rows_for_unknown_events_are_ignored():
    tombstone = uuid.UUID(int=99)
    features = assemble_features(
        EVENTS,
        [(tombstone, "sora", "sora")],
        [(tombstone, [1.0, 0.0])],
        common=frozenset(),
    )
    assert [f.event_id for f in features] == [A, B]
    assert all(f.names == frozenset() and f.centroid is None for f in features)


def test_naive_occurred_at_is_treated_as_utc():
    features = _assemble(
        [(A, "sora", "sora"), (B, "sora", "sora")],
        events=[(A, "A", BASE.replace(tzinfo=None)), (B, None, BASE + timedelta(days=3))],
    )
    assert features[0].occurred_at == BASE
    assert len(_pairs(features)) == 1


# --- load_event_features: 가짜 세션 ----------------------------------------


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return list(self._rows)


class _FakeSession:
    """읽기만 기록한다. 쓰기 계열을 부르면 `writes`에 남는다."""

    def __init__(self):
        self.statements = []
        self.writes = []

    async def execute(self, statement, *args, **kwargs):
        self.statements.append(statement)
        return _Result([])

    async def scalar(self, statement, *args, **kwargs):
        self.statements.append(statement)
        return 0

    async def commit(self):
        self.writes.append("commit")

    async def flush(self):
        self.writes.append("flush")

    def add(self, *args):
        self.writes.append("add")

    async def delete(self, *args):
        self.writes.append("delete")


def _sql(statement) -> str:
    return str(statement.compile(dialect=postgresql.dialect()))


@pytest.fixture
def alias_table(monkeypatch):
    def _set(exists: bool):
        async def _fake(session):
            return exists

        monkeypatch.setattr(event_relation_store, "alias_table_exists", _fake)

    _set(True)
    return _set


async def test_loader_only_issues_selects(alias_table):
    session = _FakeSession()
    await load_event_features(session)
    assert session.statements
    assert all(isinstance(statement, Select) for statement in session.statements)
    assert session.writes == []


async def test_loader_filters_tombstones_in_sql(alias_table):
    session = _FakeSession()
    await load_event_features(session)
    assert "tech_events.merged_into_id IS NULL" in _sql(session.statements[0])


async def test_loader_joins_aliases_when_table_exists(alias_table):
    session = _FakeSession()
    await load_event_features(session)
    assert any("entity_aliases" in _sql(s) for s in session.statements)


async def test_loader_skips_alias_join_when_table_missing(alias_table):
    alias_table(False)
    session = _FakeSession()
    await load_event_features(session)
    assert not any("entity_aliases" in _sql(s) for s in session.statements)
    assert any("document_entities" in _sql(s) for s in session.statements)


async def test_loader_returns_empty_list_on_empty_db(alias_table):
    assert await load_event_features(_FakeSession()) == []


# --- 별칭을 합산한 흔한 이름 ------------------------------------------------


class _CorpusSession(_FakeSession):
    """쿼리 모양을 보고 행을 돌려준다.

    이름 있는 문서 100건. ``open ai``와 ``openai``는 저장 키로는 3건씩(3%)이라
    기본 문턱 5% 아래지만, 대표 ``openai``로 합치면 6건(6%)이다.
    """

    async def execute(self, statement, *args, **kwargs):
        self.statements.append(statement)
        sql = _sql(statement)
        if "tech_events.title" in sql:
            return _Result(EVENTS)
        if "tech_items.embedding" in sql:
            return _Result(EMBEDDINGS)
        if "GROUP BY" in sql:
            if "entity_aliases" in sql:
                return _Result([("openai", 6)])
            return _Result([("open ai", 3), ("openai", 3)])
        return _Result([(A, "open ai", "openai"), (B, "openai", "openai")])

    async def scalar(self, statement, *args, **kwargs):
        self.statements.append(statement)
        return 100


async def test_spellings_common_only_together_are_not_a_shared_name(alias_table):
    features = await load_event_features(_CorpusSession())
    assert [f.names for f in features] == [frozenset(), frozenset()]
    assert _pairs(features) == []


async def test_folded_count_query_counts_distinct_documents_per_canonical(
    alias_table,
):
    session = _FakeSession()
    await load_event_features(session)
    (folded,) = [
        sql
        for sql in map(_sql, session.statements)
        if "GROUP BY" in sql and "entity_aliases" in sql
    ]
    assert "count(distinct(document_entities.tech_item_id))" in folded
    assert "coalesce(entity_aliases.canonical_entity_id" in folded
    assert "event_documents" not in folded  # 코퍼스 전체에서 센다


async def test_missing_alias_table_runs_no_folded_count(alias_table):
    alias_table(False)
    session = _FakeSession()
    await load_event_features(session)
    grouped = [s for s in map(_sql, session.statements) if "GROUP BY" in s]
    assert len(grouped) == 1  # common_name_keys의 것 하나뿐
