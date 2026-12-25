"""argos relation-candidates (ARG-341). DB를 쓰지 않는다 — 세션과 읽기를 가짜로 바꾼다."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

import argos.cli as cli
from argos.brain import event_relation_store, llm_client, ollama_client
from argos.brain.event_relation_candidates import EventFeatures

BASE = datetime(2026, 9, 1, tzinfo=timezone.utc)


class _Result:
    def all(self):
        return []


class _FakeSession:
    def __init__(self):
        self.statements = []
        self.writes = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, statement, *args, **kwargs):
        self.statements.append(statement)
        return _Result()

    async def scalar(self, statement, *args, **kwargs):
        self.statements.append(statement)
        return 0

    async def commit(self):
        self.writes.append("commit")

    async def flush(self):
        self.writes.append("flush")

    def add(self, *args):
        self.writes.append("add")


@pytest.fixture
def session(monkeypatch):
    fake = _FakeSession()
    monkeypatch.setattr(cli, "AsyncSessionLocal", lambda: fake)
    return fake


@pytest.fixture
def features(monkeypatch):
    def _set(result):
        async def _fake(session):
            return result

        monkeypatch.setattr(cli, "_load_relation_features_for_cli", _fake)

    return _set


def _event(n, days):
    return EventFeatures(
        event_id=uuid.UUID(int=n),
        title=f"event {n}",
        occurred_at=BASE + timedelta(days=days),
        names=frozenset({"gpt-5"}),
        centroid=(1.0, 0.0),
    )


def _example_lines(out):
    return [line for line in out.splitlines() if "→ event" in line]


def test_report_prints_counts_and_exits_zero(session, features, capsys):
    features([_event(1, 0), _event(2, 3)])
    assert cli.main(["relation-candidates"]) == 0
    out = capsys.readouterr().out
    assert "relation-candidates (read-only)" in out
    assert "살아 있는 사건: 2" in out
    assert "이름·시간 조건을 넘긴 쌍: 1" in out
    assert "현재 구간에 드는 쌍: 0" in out  # 유사도 1.0 > 상한 0.80
    assert "event 1 → event 2" in out


def test_empty_database_prints_zero_and_exits_zero(session, features, capsys):
    features([])
    assert cli.main(["relation-candidates"]) == 0
    out = capsys.readouterr().out
    assert "살아 있는 사건: 0" in out
    assert "후보 0건" in out


def test_examples_flag_limits_examples(session, features, capsys):
    features([_event(n, n * 3) for n in range(1, 5)])  # 같은 칸의 쌍 6개
    assert cli.main(["relation-candidates"]) == 0
    assert len(_example_lines(capsys.readouterr().out)) == 3  # 기본값
    assert cli.main(["relation-candidates", "--examples", "1"]) == 0
    assert len(_example_lines(capsys.readouterr().out)) == 1
    assert cli.main(["relation-candidates", "--examples", "0"]) == 0
    assert _example_lines(capsys.readouterr().out) == []


def test_negative_examples_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["relation-candidates", "--examples", "-1"])
    assert exc_info.value.code == 2


def test_config_override_is_applied(session, features, tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.toml"
    path.write_text(
        "[event_detection]\nrelation_lookback_days = 30\n", encoding="utf-8"
    )
    monkeypatch.setattr(cli.settings, "user", cli.settings.user)  # 테스트 뒤 원복
    features([])
    assert cli.main(["relation-candidates", "--config", str(path)]) == 0
    assert "relation_lookback_days=30" in capsys.readouterr().out


def test_never_calls_the_model(session, monkeypatch, capsys):
    """읽기 경로를 가짜로 바꾸지 않고 실제 로더까지 돌린 채 모델 호출을 막는다."""

    def _forbidden(*args, **kwargs):
        raise AssertionError("모델을 부르면 안 된다")

    for name in (
        "get_llm_client",
        "get_genealogist_llm_client",
        "get_event_summary_llm_client",
        "get_deep_analysis_llm_client",
        "get_taxonomy_llm_client",
    ):
        monkeypatch.setattr(llm_client, name, _forbidden)
    for name in ("_generate_raw", "query_ollama", "query_exclusive", "batch_embed", "embed"):
        monkeypatch.setattr(ollama_client, name, _forbidden)

    async def _table_exists(session):
        return True

    monkeypatch.setattr(event_relation_store, "alias_table_exists", _table_exists)

    assert cli.main(["relation-candidates"]) == 0
    assert "후보 0건" in capsys.readouterr().out


def test_session_is_read_only_and_never_committed(session, features):
    features([])
    assert cli.main(["relation-candidates"]) == 0
    assert str(session.statements[0]) == "SET TRANSACTION READ ONLY"
    assert session.writes == []
