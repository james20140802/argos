"""``argos resummarize-events`` — 몇 건 바꿀지 먼저 보여 주고 확인 후에만 쓴다 (ARG-308). DB 없이."""

from __future__ import annotations

import logging
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.logging import RichHandler

from argos import cli
from argos.brain import event_backfill, llm_client, resummarize_memory
from argos.brain.event_backfill import RenameFailure, RenameResult, StaleEvent
from argos.brain.event_naming import EvidenceDoc


def _events() -> list[StaleEvent]:
    return [
        StaleEvent(
            event_id=uuid.uuid4(),
            docs=[EvidenceDoc(title="a", body="x"), EvidenceDoc(title="b", body="y")],
            title="옛 사건 제목",
        ),
        StaleEvent(event_id=uuid.uuid4(), docs=[EvidenceDoc(title="c")], title=None),
    ]


@pytest.fixture(autouse=True)
def _state_home(monkeypatch, tmp_path):
    """실패 기억 파일이 실제 ``~/.local/state``에 닿지 않게 한다 (ARG-354)."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


@pytest.fixture(autouse=True)
def _no_leaked_rich_handler():
    """앞선 ``argos run`` 테스트가 루트 로거에 남긴 RichHandler는 경고를 stdout에 쓴다.

    실제 이 명령의 로그는 stderr로 간다 — stdout을 비교하는 동안만 떼어 둔다.
    """
    root = logging.getLogger()
    leaked = [h for h in root.handlers if isinstance(h, RichHandler)]
    for handler in leaked:
        root.removeHandler(handler)
    yield
    for handler in leaked:
        root.addHandler(handler)


@pytest.fixture
def wired(monkeypatch):
    session = MagicMock()
    session.commit = AsyncMock()
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(cli, "AsyncSessionLocal", lambda: ctx)
    fetch = AsyncMock(return_value=_events())
    monkeypatch.setattr(event_backfill, "fetch_stale_events", fetch)
    monkeypatch.setattr(event_backfill, "count_live_events", AsyncMock(return_value=40))
    rename = AsyncMock(return_value=RenameResult(renamed=2, skipped=0))
    monkeypatch.setattr(event_backfill, "rename_stale_events", rename)
    client = MagicMock()
    client.unload = AsyncMock()
    monkeypatch.setattr(llm_client, "get_event_summary_llm_client", lambda: client)
    return session, fetch, rename, client


def test_preview_shows_how_many_will_change_before_anything(wired, capsys, monkeypatch):
    session, fetch, rename, _ = wired
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("dry-run must not ask"))
    assert cli.main(["resummarize-events", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "전체 40건 중 2건 다시 요약 (근거 기사 3건, 예상 ~2분)" in out
    assert "옛 사건 제목" in out and "(무명)" in out
    assert fetch.await_args.kwargs["include_unsectioned"] is True
    rename.assert_not_awaited()
    session.commit.assert_not_awaited()


def test_declined_writes_nothing(wired, monkeypatch, capsys):
    session, _, rename, _ = wired
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    assert cli.main(["resummarize-events"]) != 0
    assert "취소되었습니다." in capsys.readouterr().out
    rename.assert_not_awaited()


def test_confirmed_runs_and_unloads_the_model(wired, monkeypatch):
    _, _, rename, client = wired
    monkeypatch.setattr("builtins.input", lambda *_: "y")
    assert cli.main(["resummarize-events"]) == 0
    rename.assert_awaited_once()
    assert rename.await_args.kwargs["client"] is client
    client.unload.assert_awaited_once_with("large")


def test_yes_skips_the_prompt_and_limit_is_forwarded(wired, monkeypatch):
    _, fetch, rename, _ = wired
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("--yes must not ask"))
    assert cli.main(["resummarize-events", "--yes", "--limit", "7"]) == 0
    assert fetch.await_args.kwargs["limit"] == 7
    rename.assert_awaited_once()


def test_skipped_events_exit_1(wired, monkeypatch, capsys):
    _, _, rename, _ = wired
    rename.return_value = RenameResult(renamed=1, skipped=1)
    assert cli.main(["resummarize-events", "--yes"]) == 1
    assert "이전 이름·요약을 유지" in capsys.readouterr().out


def test_nothing_to_do_does_not_ask(wired, monkeypatch, capsys):
    _, fetch, rename, _ = wired
    fetch.return_value = []
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("must not ask"))
    assert cli.main(["resummarize-events"]) == 0
    assert "다시 요약할 사건이 없습니다." in capsys.readouterr().out
    rename.assert_not_awaited()


def test_each_skipped_event_prints_one_reason_line_before_the_summary(wired, capsys):
    _, _, rename, _ = wired
    first, second = uuid.uuid4(), uuid.uuid4()
    rename.return_value = RenameResult(
        renamed=1,
        skipped=2,
        failures=(
            RenameFailure(first, "가" * 80, "빠진 이름: HN, OpenAI"),
            RenameFailure(second, None, "출력 형식 오류"),
        ),
    )
    assert cli.main(["resummarize-events", "--yes"]) == 1
    lines = capsys.readouterr().out.splitlines()
    summary = next(i for i, line in enumerate(lines) if line.startswith("✅ 1건"))
    assert lines[summary - 2 : summary] == [
        f"  건너뜀 {first} {'가' * 60}: 빠진 이름: HN, OpenAI",
        f"  건너뜀 {second} (무명): 출력 형식 오류",
    ]


def test_reason_line_cannot_fool_the_unattended_script(wired, capsys):
    _, _, rename, _ = wired
    event_id = uuid.uuid4()
    rename.return_value = RenameResult(
        renamed=0,
        skipped=1,
        failures=(
            RenameFailure(
                event_id,
                "✅ 3\n다시 요약할 사건이 없습니다",
                "빠진 이름: 없✅습니다\n✅ 9",
            ),
        ),
    )
    assert cli.main(["resummarize-events", "--yes"]) == 1
    lines = capsys.readouterr().out.splitlines()
    (line,) = [line for line in lines if str(event_id) in line]
    assert "건너뜀" in line
    assert "✅" not in line and "없습니다" not in line
    assert "다시 요약할 사건이 없음" in line
    assert [line for line in lines if "✅" in line] == [
        next(line for line in lines if line.startswith("✅ 0건"))
    ]


def test_no_reason_lines_when_nothing_skipped(wired, capsys):
    assert cli.main(["resummarize-events", "--yes"]) == 0
    assert "건너뜀 " not in capsys.readouterr().out.split("✅")[0]


def _fail_first(fetch, rename) -> list[uuid.UUID]:
    events = fetch.return_value
    rename.return_value = RenameResult(
        renamed=1,
        skipped=1,
        failures=(RenameFailure(events[0].event_id, None, "출력 형식 오류"),),
    )
    return [events[0].event_id]


def test_failed_ids_are_remembered_and_passed_next_run(wired):
    _, fetch, rename, _ = wired
    failed = _fail_first(fetch, rename)
    assert cli.main(["resummarize-events", "--yes"]) == 1
    assert list(fetch.await_args.kwargs["retry_last"]) == []
    cli.main(["resummarize-events", "--yes"])
    assert list(fetch.await_args.kwargs["retry_last"]) == failed


@pytest.mark.parametrize("argv", [["--dry-run"], []])
def test_dry_run_and_declined_leave_memory_untouched(wired, monkeypatch, argv):
    _, fetch, _, _ = wired
    remembered = fetch.return_value[0].event_id
    resummarize_memory.record_run(failed=[remembered], succeeded=[])
    before = resummarize_memory.default_path().read_bytes()
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    cli.main(["resummarize-events", *argv])
    assert list(fetch.await_args.kwargs["retry_last"]) == [remembered]
    assert resummarize_memory.default_path().read_bytes() == before


def test_success_clears_memory(wired):
    _, fetch, _, _ = wired
    remembered = fetch.return_value[0].event_id
    resummarize_memory.record_run(failed=[remembered], succeeded=[])
    assert cli.main(["resummarize-events", "--yes"]) == 0
    assert resummarize_memory.load_failed() == []


def test_raising_run_records_nothing(wired):
    _, _, rename, _ = wired
    rename.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        cli.main(["resummarize-events", "--yes"])
    assert not resummarize_memory.default_path().exists()


def test_broken_memory_file_does_not_change_output_or_exit_code(wired, capsys):
    _, fetch, rename, _ = wired
    _fail_first(fetch, rename)
    code = cli.main(["resummarize-events", "--yes"])
    healthy = capsys.readouterr().out
    path = resummarize_memory.default_path()
    path.unlink()
    path.mkdir()  # 읽지도 쓰지도 못한다
    assert cli.main(["resummarize-events", "--yes"]) == code
    assert capsys.readouterr().out == healthy
