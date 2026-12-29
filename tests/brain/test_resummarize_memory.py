"""재요약 실패 기억 파일 (ARG-354). DB 없이."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from argos.brain import resummarize_memory as memory

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
A, B, C = (uuid.UUID(int=n) for n in (1, 2, 3))


@pytest.fixture
def path(tmp_path):
    return tmp_path / "argos" / "resummarize_failures.json"


@pytest.mark.parametrize("kind", ["missing", "corrupt", "list", "directory", "binary"])
def test_missing_corrupt_or_unreadable_file_loads_empty(path, kind):
    path.parent.mkdir()
    if kind == "corrupt":
        path.write_text("{not json")
    elif kind == "list":
        path.write_text(json.dumps([str(A)]))
    elif kind == "directory":
        path.mkdir()
    elif kind == "binary":
        path.write_bytes(b"\xff\xfe\x00")
    assert memory.load_failed(path) == []


def test_bad_entries_are_dropped_others_kept(path):
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            {
                "not-a-uuid": T0.isoformat(),
                str(A): "yesterday",
                str(B): 5,
                str(C): T0.isoformat(),
                str(uuid.UUID(int=4)): "2025-12-31T00:00:00",  # 시간대 없음 = UTC
            }
        )
    )
    assert memory.load_failed(path) == [uuid.UUID(int=4), C]


def test_record_then_load_oldest_attempt_first(path):
    memory.record_run(failed=[B], succeeded=[], now=T0, path=path)
    memory.record_run(failed=[C, A], succeeded=[], now=T0 + timedelta(hours=1), path=path)
    assert memory.load_failed(path) == [B, A, C]  # 같은 시각은 id 순
    assert json.loads(path.read_text())[str(B)] == T0.isoformat()


def test_success_removes_and_refailure_moves_to_the_end(path):
    memory.record_run(failed=[A], succeeded=[], now=T0, path=path)
    memory.record_run(failed=[B], succeeded=[], now=T0 + timedelta(hours=1), path=path)
    memory.record_run(failed=[A], succeeded=[], now=T0 + timedelta(hours=2), path=path)
    assert memory.load_failed(path) == [B, A]
    memory.record_run(failed=[], succeeded=[B], path=path)
    assert memory.load_failed(path) == [A]


def test_unwritable_path_does_not_raise(tmp_path):
    (tmp_path / "file").write_text("x")
    memory.record_run(failed=[A], succeeded=[], path=tmp_path / "file" / "m.json")


def test_write_failure_keeps_old_file(path, monkeypatch):
    memory.record_run(failed=[A], succeeded=[], now=T0, path=path)
    before = path.read_bytes()

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    memory.record_run(failed=[B], succeeded=[A], path=path)
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


def test_default_path_honours_xdg_state_home(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert memory.default_path() == tmp_path / "argos" / "resummarize_failures.json"
    memory.record_run(failed=[A], succeeded=[])
    assert memory.load_failed() == [A]
