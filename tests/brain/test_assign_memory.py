"""배정 실패 기억 파일 (ARG-358) — DB/Ollama 불필요."""
from __future__ import annotations

import json

import pytest

from argos.brain import assign_memory
from argos.brain.assign_memory import Streak, advance, load, save, streak_lines
from argos.brain.tech_classify import AssignFailure

# conftest의 autouse 격리가 바꿔 끼우기 전의 진짜 함수.
_REAL_DEFAULT_PATH = assign_memory.default_path


def _fail(key="foo", display="Foo", stage="describe", reason="Unreadable"):
    return AssignFailure(key, display, stage, reason)


def test_default_path_follows_xdg_state_home(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert _REAL_DEFAULT_PATH() == tmp_path / "argos" / "assign_failures.json"
    monkeypatch.delenv("XDG_STATE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert _REAL_DEFAULT_PATH() == tmp_path / ".local" / "state" / "argos" / "assign_failures.json"


def test_advance_counts_only_the_same_stage_and_reason():
    first = advance({}, [_fail()], [])
    assert first == {"foo": Streak("Foo", "describe", "Unreadable", 1)}
    second = advance(first, [_fail(display="FOO")], [])
    assert second == {"foo": Streak("FOO", "describe", "Unreadable", 2)}
    assert advance(second, [_fail(stage="assign")], [])["foo"].count == 1
    assert advance(second, [_fail(reason="Timeout")], [])["foo"].count == 1


def test_advance_drops_succeeded_keeps_untouched_and_is_pure():
    before = {
        "foo": Streak("Foo", "describe", "Unreadable", 3),
        "bar": Streak("Bar", "assign", "Timeout", 2),
    }
    assert advance(before, [], ["foo", "nothing"]) == {"bar": before["bar"]}
    assert set(before) == {"foo", "bar"}


def test_save_load_round_trip(tmp_path):
    path = tmp_path / "state" / "a.json"
    entries = {"foo": Streak("Foo", "assign", "Timeout", 4)}
    save(entries, path)
    assert load(path) == entries


def test_default_path_is_used_and_isolated(tmp_path):
    save({"foo": Streak("Foo", "assign", "Timeout", 1)})
    assert assign_memory.default_path().is_relative_to(tmp_path)
    assert load() == {"foo": Streak("Foo", "assign", "Timeout", 1)}


@pytest.mark.parametrize("payload", [b"{broken", b"[1, 2]", b"3", b"\xff\xfe\x00"])
def test_unreadable_file_loads_as_empty(tmp_path, payload):
    path = tmp_path / "a.json"
    path.write_bytes(payload)
    assert load(path) == {}


def test_missing_file_loads_as_empty(tmp_path):
    assert load(tmp_path / "none.json") == {}


def test_bad_entry_is_dropped_alone(tmp_path):
    good = {"display": "Foo", "stage": "assign", "reason": "Timeout", "count": 2}
    path = tmp_path / "a.json"
    path.write_text(json.dumps({
        "foo": good,
        "a": 3,
        "b": {**good, "count": True},
        "c": {**good, "count": 0},
        "d": {**good, "count": "2"},
        "e": {**good, "display": None},
        "f": {**good, "stage": "other"},
        "g": {**good, "reason": 1},
        "h": {"display": "H"},
    }))
    assert load(path) == {"foo": Streak("Foo", "assign", "Timeout", 2)}


def test_save_to_an_unwritable_path_does_not_raise(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    save({"foo": Streak("Foo", "assign", "Timeout", 1)}, blocker / "a.json")


def test_streak_lines_shows_repeated_current_failures_only():
    streaks = {
        "apollo": Streak("Apollo", "describe", "Unreadable", 24),
        "prometheus": Streak("Prometheus", "describe", "Unreadable", 45),
        "once": Streak("Once", "describe", "Unreadable", 1),
        "stale": Streak("Stale", "describe", "Unreadable", 9),
        "slow": Streak("Slow", "assign", "Timeout", 2),
    }
    assert streak_lines(streaks, {"apollo", "prometheus", "once", "slow", "unknown"}) == [
        "🔁 연속 실패 — 설명 단계, 읽을 수 없는 응답: Prometheus 45회, Apollo 24회",
        "🔁 연속 실패 — 배정 단계, 시간 초과(일시 장애): Slow 2회",
    ]


def test_streak_lines_lists_at_most_twenty_names():
    streaks = {f"n{i:02d}": Streak(f"N{i:02d}", "describe", "Unreadable", 2) for i in range(23)}
    (line,) = streak_lines(streaks, set(streaks))
    assert line.endswith("N19 2회 외 3개") and "N20" not in line
