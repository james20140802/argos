"""argos correct-events — 수동 교정 실행·무쓰기 미리보기 (ARG-297). DB를 쓰지 않는다.

DB가 필요한 경로(후보 계산·반영)는 모듈 속성 훅을 가짜로 바꿔 끊는다.
"""
from __future__ import annotations

import sys
import uuid

import pytest

import argos.cli as cli_module
from argos.brain.event_correction import (
    AppliedMerge,
    AppliedSplit,
    CorrectionResult,
    SkippedCandidate,
)
from argos.brain.event_relation_judge import RelationJudgeReport
from argos.brain.graph_backend import GraphLibsUnavailable
from argos.brain.recluster_candidates import (
    MergeCandidate,
    ReclusterCandidates,
    SplitCandidate,
)
from argos.cli import _graph_install_commands, main
from argos.config import EventDetectionConfig, settings

D1, D2 = uuid.UUID(int=1), uuid.UUID(int=2)
E1, E2, E3, E4, E5 = (uuid.UUID(int=100 + i) for i in range(1, 6))

PERIOD = ["--from", "2026-10-01", "--to", "2026-10-10"]


def _candidates() -> ReclusterCandidates:
    return ReclusterCandidates(
        merges=(MergeCandidate(event_ids=(E1, E2), evidence_document_ids=(D1, D2)),),
        splits=(SplitCandidate(event_id=E1, groups=((D1,), (D2,))),),
    )


@pytest.fixture
def fake_recluster(monkeypatch):
    seen: dict[str, object] = {"calls": 0}

    def _set(result=None, error: Exception | None = None):
        async def _fake(session, *, start, end):
            seen["calls"] += 1
            seen["start"], seen["end"] = start, end
            if error is not None:
                raise error
            return result

        monkeypatch.setattr(cli_module, "_recluster_period_for_cli", _fake)
        return seen

    return _set


@pytest.fixture
def fake_apply(monkeypatch):
    seen: dict[str, object] = {"calls": 0}

    def _set(result=None, error: Exception | None = None):
        async def _fake(candidates):
            seen["calls"] += 1
            seen["candidates"] = candidates
            if error is not None:
                raise error
            return result

        monkeypatch.setattr(cli_module, "_apply_corrections_for_cli", _fake)
        return seen

    return _set


@pytest.fixture(autouse=True)
def fake_cleanup(monkeypatch):
    """정리는 DB를 쓰므로 이 파일의 모든 테스트에서 가짜로 바꾼다."""
    seen: dict[str, object] = {"calls": 0, "results": []}

    def _set(deleted: int = 0, error: Exception | None = None):
        async def _fake(result):
            seen["calls"] += 1
            seen["results"].append(result)
            if error is not None:
                raise error
            return deleted

        monkeypatch.setattr(cli_module, "_clean_relations_for_cli", _fake)
        return seen

    _set()
    return _set


def test_dry_run_prints_preview_and_never_applies(fake_recluster, fake_apply, capsys):
    fake_recluster(_candidates())
    applied = fake_apply(error=AssertionError("dry-run must not apply"))
    assert main(["correct-events", "--dry-run", *PERIOD]) == 0
    out = capsys.readouterr().out
    assert "합칠 후보: 1건" in out
    assert "가를 후보: 1건" in out
    assert "read-only" in out
    assert applied["calls"] == 0


def test_recluster_events_still_read_only(fake_recluster, fake_apply, capsys):
    fake_recluster(_candidates())
    applied = fake_apply(error=AssertionError("recluster-events must not apply"))
    assert main(["recluster-events", *PERIOD]) == 0
    assert "recluster-events (read-only)" in capsys.readouterr().out
    assert applied["calls"] == 0


def test_apply_passes_period_and_prints_applied_and_skipped(
    fake_recluster, fake_apply, capsys
):
    recluster = fake_recluster(_candidates())
    applied = fake_apply(
        CorrectionResult(
            merges=[AppliedMerge(E1, (E2,), 3)],
            splits=[AppliedSplit(E3, (E4,))],
            skipped=[SkippedCandidate("split", (E5,), "capped")],
        )
    )
    assert main(["correct-events", *PERIOD]) == 0
    out = capsys.readouterr().out
    assert recluster["start"].date().isoformat() == "2026-10-01"
    assert recluster["end"].date().isoformat() == "2026-10-10"
    assert applied["calls"] == 1
    assert "합침 반영: 1건" in out
    assert "가름 반영: 1건" in out
    assert "건너뜀: 1건" in out
    assert "capped" in out
    assert str(E1) in out


def test_apply_failure_exits_nonzero_without_traceback(
    fake_recluster, fake_apply, capsys
):
    fake_recluster(_candidates())
    fake_apply(error=RuntimeError("boom"))
    assert main(["correct-events", *PERIOD]) == 1
    captured = capsys.readouterr()
    assert "boom" in captured.out + captured.err
    assert "Traceback" not in captured.out + captured.err


def test_compute_failure_exits_nonzero(fake_recluster, fake_apply, capsys):
    fake_recluster(error=OSError("db down"))
    applied = fake_apply(CorrectionResult())
    assert main(["correct-events", *PERIOD]) == 1
    captured = capsys.readouterr()
    assert "db down" in captured.out + captured.err
    assert "Traceback" not in captured.out + captured.err
    assert applied["calls"] == 0


def test_missing_graph_libs_warns_and_exits_zero(fake_recluster, fake_apply, capsys):
    fake_recluster(error=GraphLibsUnavailable())
    applied = fake_apply(CorrectionResult())
    assert main(["correct-events", *PERIOD]) == 0
    captured = capsys.readouterr()
    assert "WARNING" in captured.out + captured.err
    assert _graph_install_commands() in captured.out + captured.err
    assert applied["calls"] == 0


@pytest.mark.parametrize("extra", [[], ["--dry-run"]])
def test_end_before_start_is_rejected(extra, fake_recluster, fake_apply, capsys):
    recluster = fake_recluster(_candidates())
    applied = fake_apply(CorrectionResult())
    code = main(
        ["correct-events", *extra, "--from", "2026-10-10", "--to", "2026-10-01"]
    )
    assert code == 2
    assert "--to" in capsys.readouterr().err
    assert recluster["calls"] == 0
    assert applied["calls"] == 0


def test_empty_exception_message_names_the_type(fake_recluster, fake_apply, capsys):
    fake_recluster(error=TimeoutError())
    fake_apply(CorrectionResult())
    assert main(["correct-events", *PERIOD]) == 1
    captured = capsys.readouterr()
    assert "TimeoutError" in captured.err
    assert "교정 실패 — 기존 묶음은 그대로다: TimeoutError" in captured.err


def test_print_failure_after_apply_is_not_reported_as_correction_failure(
    monkeypatch, fake_recluster, fake_apply, capsys
):
    fake_recluster(_candidates())
    applied = fake_apply(CorrectionResult())

    def _boom(*args, **kwargs):
        raise RuntimeError("stdout closed")

    monkeypatch.setattr(cli_module, "_print_correction_result", _boom)
    with pytest.raises(RuntimeError, match="stdout closed"):
        main(["correct-events", *PERIOD])
    assert applied["calls"] == 1
    assert "교정 실패" not in capsys.readouterr().err


# --- ARG-342: 교정 뒤 이어진 사건 판정 -----------------------------------------


@pytest.fixture
def fake_judge(monkeypatch):
    seen: dict[str, int] = {"calls": 0}

    def _set(report=None, error: Exception | None = None):
        async def _fake():
            seen["calls"] += 1
            if error is not None:
                raise error
            return report

        monkeypatch.setattr(cli_module, "_judge_relations_for_cli", _fake)
        return seen

    return _set


def _enable_judge(monkeypatch, value: bool = True) -> None:
    monkeypatch.setattr(settings.user.event_detection, "relation_judge_enabled", value)


def test_relation_judge_off_by_default_is_never_called(
    monkeypatch, fake_recluster, fake_apply, fake_judge, capsys
):
    assert EventDetectionConfig().relation_judge_enabled is False
    assert EventDetectionConfig().relation_judge_max_pairs == 300
    _enable_judge(monkeypatch, False)
    fake_recluster(_candidates())
    fake_apply(CorrectionResult())
    judged = fake_judge(error=AssertionError("off"))
    assert main(["correct-events", *PERIOD]) == 0
    assert "이어진 사건 판정" not in capsys.readouterr().out
    assert judged["calls"] == 0


def test_relation_judge_runs_after_corrections_are_printed(
    monkeypatch, fake_recluster, fake_apply, fake_judge, capsys
):
    _enable_judge(monkeypatch)
    fake_recluster(_candidates())
    fake_apply(CorrectionResult())
    judged = fake_judge(RelationJudgeReport(model="m", candidates=4, asked=4))
    assert main(["correct-events", *PERIOD]) == 0
    out = capsys.readouterr().out
    assert judged["calls"] == 1
    assert out.index("합침 반영") < out.index("이어진 사건 판정: 후보 4쌍, 물음 4쌍")


@pytest.mark.parametrize(
    "extra, recluster_error, apply_error",
    [
        (["--dry-run"], None, None),
        ([], OSError("db down"), None),
        ([], None, RuntimeError("boom")),
        ([], GraphLibsUnavailable(), None),
    ],
)
def test_relation_judge_skipped_on_dry_run_failure_and_missing_libs(
    extra, recluster_error, apply_error,
    monkeypatch, fake_recluster, fake_apply, fake_judge,
):
    _enable_judge(monkeypatch)
    fake_recluster(_candidates(), error=recluster_error)
    fake_apply(CorrectionResult(), error=apply_error)
    judged = fake_judge(RelationJudgeReport(model="m"))
    main(["correct-events", *extra, *PERIOD])
    assert judged["calls"] == 0


def test_relation_judge_exception_is_one_line_and_exit_zero(
    monkeypatch, fake_recluster, fake_apply, fake_judge, capsys
):
    _enable_judge(monkeypatch)
    fake_recluster(_candidates())
    fake_apply(CorrectionResult())
    fake_judge(error=RuntimeError("boom\nsecond line"))
    assert main(["correct-events", *PERIOD]) == 0
    captured = capsys.readouterr()
    assert "합침 반영" in captured.out
    assert "이어진 사건 판정: 실패 — RuntimeError: boom\n" in captured.out
    assert "second line" not in captured.out + captured.err
    assert "Traceback" not in captured.out + captured.err


def test_relation_judge_failure_report_exits_zero(
    monkeypatch, fake_recluster, fake_apply, fake_judge, capsys
):
    _enable_judge(monkeypatch)
    fake_recluster(_candidates())
    fake_apply(CorrectionResult())
    fake_judge(RelationJudgeReport(model="m", failure="Ollama 연결 실패"))
    assert main(["correct-events", *PERIOD]) == 0
    assert "실패 — Ollama 연결 실패 (저장 0건은 유지)" in capsys.readouterr().out


# --- ARG-344: 합침·가름이 낀 관계 줄 정리 ---------------------------------------


def test_cleanup_runs_with_judge_off_and_prints_count(
    monkeypatch, fake_recluster, fake_apply, fake_cleanup, capsys
):
    _enable_judge(monkeypatch, False)
    result = CorrectionResult(merges=[AppliedMerge(E1, (E2,), 3)])
    fake_recluster(_candidates())
    fake_apply(result)
    cleaned = fake_cleanup(2)
    assert main(["correct-events", *PERIOD]) == 0
    out = capsys.readouterr().out
    assert cleaned["results"] == [result]
    assert out.index("합침 반영") < out.index("이어진 사건 정리: 2줄 지움")


def test_cleanup_zero_prints_nothing(fake_recluster, fake_apply, fake_cleanup, capsys):
    fake_recluster(_candidates())
    fake_apply(CorrectionResult())
    cleaned = fake_cleanup(0)
    assert main(["correct-events", *PERIOD]) == 0
    assert cleaned["calls"] == 1
    assert "이어진 사건" not in capsys.readouterr().out


def test_cleanup_failure_is_one_line_exit_zero_and_judge_still_runs(
    monkeypatch, fake_recluster, fake_apply, fake_cleanup, fake_judge, capsys
):
    _enable_judge(monkeypatch)
    fake_recluster(_candidates())
    fake_apply(CorrectionResult())
    fake_cleanup(error=RuntimeError("boom\nsecond line"))
    judged = fake_judge(RelationJudgeReport(model="m"))
    assert main(["correct-events", *PERIOD]) == 0
    captured = capsys.readouterr()
    assert judged["calls"] == 1
    assert "합침 반영" in captured.out
    assert "이어진 사건 정리: 실패 — RuntimeError: boom\n" in captured.out
    assert "교정 실패" not in captured.out + captured.err
    assert "second line" not in captured.out + captured.err
    assert "Traceback" not in captured.out + captured.err


def test_cleanup_runs_before_judge(
    monkeypatch, fake_recluster, fake_apply, fake_cleanup, capsys
):
    _enable_judge(monkeypatch)
    fake_recluster(_candidates())
    fake_apply(CorrectionResult())
    cleaned = fake_cleanup(1)
    order: list[int] = []

    async def _judge():
        order.append(cleaned["calls"])
        return RelationJudgeReport(model="m")

    monkeypatch.setattr(cli_module, "_judge_relations_for_cli", _judge)
    assert main(["correct-events", *PERIOD]) == 0
    out = capsys.readouterr().out
    assert order == [1]
    assert out.index("이어진 사건 정리") < out.index("이어진 사건 판정")


@pytest.mark.parametrize(
    "extra, recluster_error, apply_error",
    [
        (["--dry-run"], None, None),
        ([], OSError("db down"), None),
        ([], None, RuntimeError("boom")),
        ([], GraphLibsUnavailable(), None),
    ],
)
def test_cleanup_skipped_on_dry_run_failure_and_missing_libs(
    extra, recluster_error, apply_error, fake_recluster, fake_apply, fake_cleanup
):
    fake_recluster(_candidates(), error=recluster_error)
    fake_apply(CorrectionResult(), error=apply_error)
    cleaned = fake_cleanup(1)
    main(["correct-events", *extra, *PERIOD])
    assert cleaned["calls"] == 0


def test_correction_report_is_flushed_before_judge(
    monkeypatch, fake_recluster, fake_apply, capsys
):
    """판정 중에 프로세스가 죽어도 교정 보고는 launchd 로그에 남는다."""
    _enable_judge(monkeypatch)
    fake_recluster(_candidates())
    fake_apply(CorrectionResult())
    order: list[str] = []

    async def _judge():
        order.append("judge")
        return RelationJudgeReport(model="m")

    monkeypatch.setattr(cli_module, "_judge_relations_for_cli", _judge)
    monkeypatch.setattr(sys.stdout, "flush", lambda: order.append("flush"))
    assert main(["correct-events", *PERIOD]) == 0
    assert order[:2] == ["flush", "judge"]
