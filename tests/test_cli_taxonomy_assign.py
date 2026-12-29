"""`argos taxonomy assign/why/eval` (ARG-313) — 목 세션·가짜 계획, DB/Ollama 불필요.

자동화 셸의 FORCE_COLOR 영향을 피하려면 `env -u FORCE_COLOR`로 실행한다.
"""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from argos import cli, taxonomy_cli
from argos.brain import assign_memory
from argos.brain import taxonomy as tx
from argos.brain import taxonomy_store
from argos.brain import tech_classify_store as store
from argos.brain.tech_classify import (
    AssignFailure,
    AssignmentWrite,
    AssignPlan,
    ExistingProfile,
    ProfileWrite,
    TargetInput,
    build_plan,
    leaves_of,
)
from argos.config import TaxonomyConfig, settings
from argos.models.role_assignment import AssignmentSource
from argos.models.technology_profile import TechVerdict

ROOT = Path(__file__).resolve().parents[1]


class FakeSession:
    def __init__(self):
        self.commits = 0

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        pass


class FakeFactory:
    def __init__(self, session):
        self.session = session

    def __call__(self):
        return self

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *exc):
        return False


def _row(eid, docs, described=None, source=None):
    profile = (
        None if described is None
        else ExistingProfile(TechVerdict.TECHNOLOGY, None, "k", "설명", "role", described)
    )
    return store.NameRow(eid, eid, eid.upper(), docs, profile, source)


def _fail(key, stage="describe", reason="Unreadable"):
    return AssignFailure(key, key.upper(), stage, reason)


def _plan():
    return AssignPlan(
        run_id=uuid.uuid4(),
        profiles=(ProfileWrite("e1", "claude code", "Claude Code", TechVerdict.TECHNOLOGY,
                               description="코드를 짜는 에이전트", described_doc_count=3),
                  ProfileWrite("e2", "scion", "Scion", TechVerdict.INSUFFICIENT,
                               described_doc_count=2)),
        assignments=(
            AssignmentWrite("e1", "claude code", "Claude Code", "b1", "에이전트 > 코딩", None, {}),
            AssignmentWrite("e2", "scion", "Scion", None, None, "InsufficientEvidence", {}),
        ),
        screened=(("AI", "Common"),),
        llm_calls=3,
    )


@pytest.fixture
def env(monkeypatch):
    state = {
        "tree": tx.SPIKE_SEED, "written": [], "tables": True,
        # 처리 대상: 새 이름 e1·e2, 다시 설명 e3. e4는 설명만 있는 배정 대기.
        "rows": [
            _row("e1", 3), _row("e2", 2),
            _row("e3", 9, described=4, source=AssignmentSource.AUTO), _row("e4", 2, described=2),
        ],
        "plan": _plan(),
    }
    session = FakeSession()
    state["session"] = session
    monkeypatch.setattr(taxonomy_cli, "AsyncSessionLocal", FakeFactory(session))

    async def load_confirmed(_s):
        return state["tree"]

    async def tables_exist(_s):
        return state["tables"]

    async def load_name_rows(_s):
        return state["rows"]

    real_select = store.select_targets

    def select_targets(rows, cfg, *, all_names=False, limit=None):
        state.setdefault("select", (all_names, limit))  # 첫 호출 = 이번 회의 대상 고르기
        return real_select(rows, cfg, all_names=all_names, limit=limit)

    async def collect(_s, selected, rows):
        state["collected"] = [r.entity_id for r, _d in selected]
        return [TargetInput("e1", "claude code", "Claude Code", 3, (), None)]

    async def current(_s, tree):
        return {}

    async def make_plan(tree, inputs, cur, deadline=None):
        state["deadline"] = deadline
        state["made"] = state.get("made", 0) + 1
        return state["plan"]

    async def write_plan(_s, plan):
        state["written"].append(plan)
        return 3

    monkeypatch.setattr(taxonomy_store, "load_confirmed", load_confirmed)
    monkeypatch.setattr(store, "tables_exist", tables_exist)
    monkeypatch.setattr(store, "load_name_rows", load_name_rows)
    monkeypatch.setattr(store, "select_targets", select_targets)
    monkeypatch.setattr(store, "current_assignments", current)
    monkeypatch.setattr(store, "write_plan", write_plan)
    monkeypatch.setattr(taxonomy_cli, "_collect_inputs", collect)
    monkeypatch.setattr(taxonomy_cli, "_make_plan", make_plan)
    return state


def run(*argv):
    return cli.main(["taxonomy", *argv])


def test_assign_without_confirmed_tree_explains_and_exits_ok(env, capsys):
    env["tree"] = None
    assert run("assign", "--yes") == 0
    assert "먼저 `argos taxonomy draft`" in capsys.readouterr().out
    assert env["written"] == []


def test_assign_dry_run_shows_preview_and_never_writes(env, capsys):
    assert run("assign", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "■ 에이전트 > 코딩 (1)" in out
    assert "Claude Code — 코드를 짜는 에이전트" in out
    assert "Scion (InsufficientEvidence)" in out
    assert "AI (Common)" in out
    assert env["written"] == []


def test_assign_asks_and_writes_the_same_plan_without_recomputing(env, capsys, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _p: "n")
    assert run("assign") == 1
    assert env["written"] == []

    monkeypatch.setattr("builtins.input", lambda _p: "y")
    assert run("assign") == 0
    assert len(env["written"]) == 1 and env["made"] == 2  # 실행마다 한 번만 계산
    assert env["session"].commits == 1


def test_assign_yes_for_scheduler_and_all_flag(env, capsys):
    assert run("assign", "--yes", "--all") == 0
    assert env.pop("select") == (True, None)  # 소급은 회당 상한 없음
    assert run("assign", "--yes") == 0
    assert env["select"] == (False, 200)


def test_assign_only_named_or_truth_file_names(env, capsys, monkeypatch):
    got = {}

    def select_targets(subset, cfg, *, all_names=False, limit=None):
        if all_names:
            got["subset"] = [r.entity_id for r in subset]
        return [(subset[0], True)] if subset else []

    async def resolve(_s, name):
        return {"codex": ("e2", "codex", "Codex")}.get(name.lower())

    monkeypatch.setattr(store, "select_targets", select_targets)
    monkeypatch.setattr(store, "resolve_canonical", resolve)
    assert run("assign", "--dry-run", "--name", "Codex", "--name", "nope") == 0
    assert got == {"subset": ["e2"]}
    assert "이름을 찾을 수 없습니다: 'nope'" in capsys.readouterr().out

    got.clear()
    truth = ROOT / "evals" / "taxonomy_truth_arg313.json"
    assert run("assign", "--dry-run", "--names-from", str(truth)) == 0
    assert got["subset"] == ["e2"]  # 정답 33개 중 DB에 있는 것만


BEFORE = "새 이름 2개 · 배정만 1개 · 다시 설명 1개"
# 계획(_plan)은 e1·e2를 배정한다 — e3·e4가 남는다.
AFTER = "새 이름 2 → 0개 · 배정만 1 → 1개 · 다시 설명 1 → 1개"
SAME = "새 이름 2 → 2개 · 배정만 1 → 1개 · 다시 설명 1 → 1개"
ZERO = "새 이름 0개 · 배정만 0개 · 다시 설명 0개"
NONE_WAITING = "새 이름 0 → 0개 · 배정만 0 → 0개 · 다시 설명 0 → 0개"


def _counts(out):
    heads = ("처리:", "남은 대기:", "처리 예정:", "기록하면 남을 대기:")
    return [line for line in out.splitlines() if line.startswith(heads)]


def _skip_e3(env):
    """e1·e2는 배정, e3은 LLM 실패, e4는 배정."""
    plan = _plan()
    env["plan"] = replace(
        plan,
        assignments=(*plan.assignments,
                     AssignmentWrite("e4", "e4", "E4", "b1", "에이전트 > 코딩", None, {})),
        failures=(_fail("e3"),),
    )


def test_assign_yes_reports_processed_and_waiting(env, capsys):
    _skip_e3(env)
    assert run("assign", "--yes") == 0
    assert _counts(capsys.readouterr().out) == [
        "처리: 새 이름 2개 · 배정만 1개 · 다시 설명 0개",
        "남은 대기: 새 이름 2 → 0개 · 배정만 1 → 0개 · 다시 설명 1 → 1개",
    ]


def test_assign_waiting_counts_cover_all_rows_beyond_the_limit(env, capsys):
    env["plan"] = AssignPlan(run_id=uuid.uuid4(), profiles=(
        ProfileWrite("e1", "e1", "E1", TechVerdict.NOT_TECHNOLOGY, described_doc_count=3),
    ), unassign=(("e1", "E1"),))
    assert run("assign", "--yes", "--limit", "1") == 0
    assert _counts(capsys.readouterr().out) == [
        "처리: 새 이름 1개 · 배정만 0개 · 다시 설명 0개",
        "남은 대기: 새 이름 2 → 1개 · 배정만 1 → 1개 · 다시 설명 1 → 1개",
    ]


def test_assign_dry_run_reports_only_the_planned_form(env, capsys):
    assert run("assign", "--dry-run") == 0
    assert _counts(capsys.readouterr().out) == [
        "처리 예정: 새 이름 2개 · 배정만 1개 · 다시 설명 1개",
        f"기록하면 남을 대기: {AFTER}",
    ]


def test_assign_interactive_answers(env, capsys, monkeypatch):
    planned = ["처리 예정: 새 이름 2개 · 배정만 1개 · 다시 설명 1개", f"기록하면 남을 대기: {AFTER}"]

    def answer(reply):
        def ask(_prompt):
            assert _counts(capsys.readouterr().out) == planned  # 질문 앞에 예정
            return reply
        monkeypatch.setattr("builtins.input", ask)

    answer("n")
    assert run("assign") == 1
    assert _counts(capsys.readouterr().out) == [f"남은 대기: {BEFORE}"]
    answer("y")
    assert run("assign") == 0
    assert _counts(capsys.readouterr().out) == [
        "처리: 새 이름 2개 · 배정만 1개 · 다시 설명 1개", f"남은 대기: {AFTER}",
    ]


def test_assign_all_shows_reassigned_count(env, capsys):
    env["rows"].append(_row("e5", 4, described=4, source=AssignmentSource.AUTO))
    assert run("assign", "--yes", "--all") == 0
    assert _counts(capsys.readouterr().out)[0] == (
        "처리: 새 이름 2개 · 배정만 1개 · 다시 설명 1개 · 다시 배정 1개"
    )


@pytest.mark.parametrize(
    "rows, message, waiting",
    [([], "새로 배정할 기술 없음", NONE_WAITING), (None, "변경 없음", SAME)],
)
def test_assign_with_nothing_to_write_still_reports(env, capsys, rows, message, waiting):
    if rows is None:
        env["plan"] = AssignPlan(
            run_id=uuid.uuid4(), failures=tuple(_fail(k) for k in ("e1", "e2", "e3", "e4"))
        )
    else:
        env["rows"] = rows
    assert run("assign", "--yes") == 0
    out = capsys.readouterr().out
    assert message in out
    assert _counts(out) == [f"처리: {ZERO}", f"남은 대기: {waiting}"]
    assert run("assign", "--dry-run") == 0
    assert _counts(capsys.readouterr().out) == [
        f"처리 예정: {ZERO}", f"기록하면 남을 대기: {waiting}"
    ]
    assert env["written"] == []


def test_assign_without_tables_tells_to_migrate(env, capsys):
    env["tables"] = False
    assert run("assign") == 1
    assert "alembic upgrade head" in capsys.readouterr().out


def test_eval_assignments_file_reproduces_spike_d(capsys):
    rc = run(
        "eval",
        "--truth", str(ROOT / "evals" / "taxonomy_truth_arg313.json"),
        "--assignments", str(ROOT / "tests" / "brain" / "fixtures" / "taxonomy_spike" / "assignD.json"),
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "F1 0.81" in out and "정밀도 0.82" in out and "재현율 0.80" in out


def test_eval_confirmed_reads_db_labels(env, capsys, monkeypatch):
    async def labels(_s, gold):
        return {"Codex": "b1", "Claude Code": "b1", "Cursor": None}

    monkeypatch.setattr(store, "assigned_labels", labels)
    assert run("eval", "--truth", str(ROOT / "evals" / "taxonomy_truth_arg313.json")) == 0
    out = capsys.readouterr().out
    assert "확정 트리" in out
    assert "미분류(단독 처리) 1개: Cursor" in out
    assert "DB/결과에 없는 이름(단독 처리) 30개" in out


def test_why_prints_branch_and_evidence(env, capsys, monkeypatch):
    profile = SimpleNamespace(verdict=TechVerdict.TECHNOLOGY, not_tech_reason=None, kind="coding agent",
                              description="코드를 짜는 에이전트", described_doc_count=12, model="gemma4:26b")
    assignment = SimpleNamespace(
        source=SimpleNamespace(value="Auto"), unclassified_reason=None,
        evidence={
            "neighbors": [{"name": "codex", "count": 4, "branch": "에이전트 > 코딩",
                           "examples": ["Claude Code, Codex, and Cursor"]}],
            "isa": ["terminal coding agent"], "external_tags": ["gh:cli"],
            "sentence_count": 9, "llm_reason": "listed with coding agents",
        },
    )

    async def explain(_s, name, tree):
        return store.Explanation("Claude Code", "claude code", profile, assignment, "에이전트 > 코딩")

    monkeypatch.setattr(store, "explain", explain)
    assert run("why", "claude code") == 0
    out = capsys.readouterr().out
    for s in ("갈래: 에이전트 > 코딩", "codex (4회", "Claude Code, Codex, and Cursor",
              "is a terminal coding agent", "gh:cli", "문장 수: 9", "LLM 이유"):
        assert s in out


def test_why_names_the_meanings_of_an_ambiguous_name(env, capsys, monkeypatch):
    profile = SimpleNamespace(verdict=TechVerdict.INSUFFICIENT, not_tech_reason=None, kind=None,
                              description=None, described_doc_count=4, model="gemma4:26b")
    assignment = SimpleNamespace(
        source=SimpleNamespace(value="Auto"), unclassified_reason="MultipleMeanings",
        evidence={"meanings": ["monitoring tool", "GPU supercluster"]},
    )

    async def explain(_s, name, tree):
        return store.Explanation("Prometheus", "prometheus", profile, assignment, None)

    monkeypatch.setattr(store, "explain", explain)
    assert run("why", "Prometheus") == 0
    assert (
        "갈래: 미분류 (MultipleMeanings — 뜻이 여러 개라 하나로 정할 수 없음: "
        "monitoring tool / GPU supercluster)"
    ) in capsys.readouterr().out


def test_taxonomy_batch_limit_defaults():
    cfg = TaxonomyConfig()
    assert (cfg.max_per_run, cfg.max_run_minutes, cfg.stop_before_run_minutes) == (200, 60, 15)


@pytest.mark.parametrize(
    "now, run_time, want",
    [
        ((4, 30), "06:00", (30, 5, 30)),  # 60분 상한이 먼저
        ((5, 0), "06:00", (30, 5, 45)),  # 수집 여유가 먼저
        ((5, 50), "06:00", (30, 5, 45)),  # 이미 지남 -> 아무것도 시도하지 않는다
        ((6, 0), "06:00", (30, 7, 0)),  # 다음 수집은 내일
        ((14, 0), "06:00", (30, 15, 0)),
        ((23, 50), "00:30", (31, 0, 15)),
        ((5, 50), "6시", (30, 6, 50)),  # 읽을 수 없는 수집 시각 -> 시간 상한만
    ],
)
def test_batch_deadline(now, run_time, want):
    got = taxonomy_cli._batch_deadline(datetime(2026, 12, 30, *now), TaxonomyConfig(), run_time)
    assert got == datetime(2026, 12, *want)


def test_assign_daily_passes_a_deadline_but_all_and_names_do_not(env, monkeypatch):
    stop = datetime(2026, 12, 30, 5, 30)
    seen = []

    def batch_deadline(now, cfg, run_time):
        seen.append(run_time)
        return stop

    async def resolve(_s, name):
        return ("e2", "e2", "E2")

    monkeypatch.setattr(taxonomy_cli, "_batch_deadline", batch_deadline)
    monkeypatch.setattr(store, "resolve_canonical", resolve)
    assert run("assign", "--yes") == 0
    assert env["deadline"] == stop.timestamp() and seen == [settings.user.run.time]
    truth = ROOT / "evals" / "taxonomy_truth_arg313.json"
    for extra in (["--all"], ["--name", "e2"], ["--names-from", str(truth)]):
        env["deadline"] = "unset"
        assert run("assign", "--yes", *extra) == 0
        assert env["deadline"] is None, extra
    assert len(seen) == 1


def test_assign_daily_spreads_redescribes_between_new_names(env):
    assert run("assign", "--dry-run") == 0
    assert env["collected"] == ["e1", "e2", "e3", "e4"]
    assert run("assign", "--dry-run", "--all") == 0
    assert env["collected"] == ["e3", "e1", "e2", "e4"]


def test_assign_deferred_names_are_not_processed_and_keep_waiting(env, capsys):
    env["plan"] = replace(_plan(), deferred=("E3", "E4"), deferred_keys=("e3", "e4"))
    assert run("assign", "--yes") == 0
    out = capsys.readouterr().out
    assert "시간 상한으로 이번에 다루지 못한 이름 2개" in out
    assert _counts(out) == [
        "처리: 새 이름 2개 · 배정만 0개 · 다시 설명 0개", f"남은 대기: {AFTER}",
    ]


def test_assign_past_the_deadline_writes_nothing_and_reports(env, capsys, monkeypatch):
    async def make_plan(tree, inputs, cur, deadline=None):
        return await build_plan(
            inputs, leaves_of(tree), None, TaxonomyConfig(), current=cur, deadline=deadline
        )

    monkeypatch.setattr(taxonomy_cli, "_make_plan", make_plan)
    monkeypatch.setattr(
        taxonomy_cli, "_batch_deadline", lambda *_a: datetime(2000, 1, 1)
    )
    assert run("assign", "--yes") == 0
    out = capsys.readouterr().out
    assert "변경 없음" in out and "(LLM 호출 0회)" in out
    assert _counts(out) == [f"처리: {ZERO}", f"남은 대기: {SAME}"]
    assert env["written"] == [] and env["session"].commits == 0


# --- ARG-358: 계속 실패하는 이름 --------------------------------------- #
STREAK = "🔁 연속 실패 — 설명 단계, 읽을 수 없는 응답: E3 {}회"


def _stored():
    return {key: s.count for key, s in assign_memory.load().items()}


def _streaks(out):
    return [line for line in out.splitlines() if line.startswith("🔁")]


def test_assign_shows_a_repeated_failure_and_clears_it_on_success(env, capsys):
    _skip_e3(env)
    assert run("assign", "--yes") == 0
    assert _streaks(capsys.readouterr().out) == [] and _stored() == {"e3": 1}
    assert run("assign", "--yes") == 0
    out = capsys.readouterr().out
    assert STREAK.format(2) in out
    lines = out.splitlines()
    assert lines[lines.index(STREAK.format(2)) + 1].startswith("처리:")  # 개수 바로 앞
    env["plan"] = _plan()
    assert run("assign", "--yes") == 0
    assert _streaks(capsys.readouterr().out) == [] and _stored() == {}


def test_assign_deferred_name_keeps_its_count(env):
    _skip_e3(env)
    assert run("assign", "--yes") == 0
    env["plan"] = replace(_plan(), deferred=("E3",), deferred_keys=("e3",))
    assert run("assign", "--yes") == 0
    assert _stored() == {"e3": 1}


@pytest.mark.parametrize("argv, reply", [(("--dry-run",), None), ((), "n")])
def test_assign_without_writing_leaves_the_memory_alone(env, capsys, monkeypatch, argv, reply):
    _skip_e3(env)
    assign_memory.save({"e3": assign_memory.Streak("E3", "describe", "Unreadable", 2)})
    before = assign_memory.default_path().read_bytes()
    monkeypatch.setattr("builtins.input", lambda _p: reply)
    run("assign", *argv)
    assert _streaks(capsys.readouterr().out) == [STREAK.format(2)]  # 저장된 횟수
    assert assign_memory.default_path().read_bytes() == before


def test_assign_records_failures_even_when_nothing_is_written(env, capsys):
    env["plan"] = AssignPlan(run_id=uuid.uuid4(), failures=(_fail("e3"),))
    assert run("assign", "--yes") == 0
    assert run("assign", "--dry-run") == 0
    assert _stored() == {"e3": 1}
    capsys.readouterr()
    assert run("assign", "--yes") == 0
    out = capsys.readouterr().out
    assert "변경 없음" in out and STREAK.format(2) in out and _stored() == {"e3": 2}
    assert run("assign", "--dry-run") == 0
    assert _streaks(capsys.readouterr().out) == [STREAK.format(2)] and _stored() == {"e3": 2}


def test_assign_does_not_record_when_writing_fails(env, monkeypatch):
    async def write_plan(_s, plan):
        raise RuntimeError("db down")

    _skip_e3(env)
    monkeypatch.setattr(store, "write_plan", write_plan)
    with pytest.raises(RuntimeError, match="db down"):
        run("assign", "--yes")
    assert not assign_memory.default_path().exists()


def test_assign_with_an_unreadable_memory_path_still_writes(env):
    _skip_e3(env)
    assign_memory.default_path().mkdir()
    assert run("assign", "--yes") == 0
    assert len(env["written"]) == 1 and env["session"].commits == 1


@pytest.mark.parametrize("argv, reply", [(("--dry-run",), None), ((), "n")])
def test_assign_preview_hides_a_streak_of_another_failure(env, capsys, monkeypatch, argv, reply):
    _skip_e3(env)
    env["plan"] = replace(env["plan"], failures=(_fail("e3", reason="Timeout"),))
    assign_memory.save({"e3": assign_memory.Streak("E3", "describe", "Unreadable", 2)})
    monkeypatch.setattr("builtins.input", lambda _p: reply)
    run("assign", *argv)
    assert _streaks(capsys.readouterr().out) == []


def test_make_plan_forwards_the_deadline(monkeypatch):
    from argos.brain import llm_client, taxonomy_draft, tech_classify

    seen = {}

    class Llm:
        async def unload(self, _role):
            pass

    async def unload_resident():
        pass

    async def fake_build_plan(*_a, **kw):
        seen.update(kw)
        return "plan"

    monkeypatch.setattr(llm_client, "get_taxonomy_llm_client", Llm)
    monkeypatch.setattr(taxonomy_draft, "_unload_resident_models", unload_resident)
    monkeypatch.setattr(tech_classify, "build_plan", fake_build_plan)
    got = asyncio.run(taxonomy_cli._make_plan(tx.SPIKE_SEED, [], {}, 123.0))
    assert got == "plan" and seen["deadline"] == 123.0


def test_assign_limit_help_mentions_the_time_limit(capsys):
    with pytest.raises(SystemExit):
        run("assign", "--help")
    out = capsys.readouterr().out
    # argparse 줄바꿈은 공백 없는 낱말도 자를 수 있어 공백을 모두 지우고 본다.
    text = "".join(out.split())
    assert "taxonomy.max_run_minutes" in text and "run.time" in text
