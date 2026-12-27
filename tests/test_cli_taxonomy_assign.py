"""`argos taxonomy assign/why/eval` (ARG-313) — 목 세션·가짜 계획, DB/Ollama 불필요.

자동화 셸의 FORCE_COLOR 영향을 피하려면 `env -u FORCE_COLOR`로 실행한다.
"""
from __future__ import annotations

import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from argos import cli, taxonomy_cli
from argos.brain import taxonomy as tx
from argos.brain import taxonomy_store
from argos.brain import tech_classify_store as store
from argos.brain.tech_classify import (
    AssignmentWrite,
    AssignPlan,
    ExistingProfile,
    ProfileWrite,
    TargetInput,
)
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
        return [TargetInput("e1", "claude code", "Claude Code", 3, (), None)]

    async def current(_s, tree):
        return {}

    async def make_plan(tree, inputs, cur):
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
    assert env["select"] == (False, 40)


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
AFTER = "새 이름 0개 · 배정만 1개 · 다시 설명 1개"
ZERO = "새 이름 0개 · 배정만 0개 · 다시 설명 0개"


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
        skipped=(("E3", "describe"),), skipped_keys=("e3",),
    )


def test_assign_yes_reports_processed_and_waiting(env, capsys):
    _skip_e3(env)
    assert run("assign", "--yes") == 0
    assert _counts(capsys.readouterr().out) == [
        "처리: 새 이름 2개 · 배정만 1개 · 다시 설명 0개",
        "남은 대기: 새 이름 0개 · 배정만 0개 · 다시 설명 1개",
    ]


def test_assign_waiting_counts_cover_all_rows_beyond_the_limit(env, capsys):
    env["plan"] = AssignPlan(run_id=uuid.uuid4(), profiles=(
        ProfileWrite("e1", "e1", "E1", TechVerdict.NOT_TECHNOLOGY, described_doc_count=3),
    ), skipped=(), unassign=(("e1", "E1"),))
    assert run("assign", "--yes", "--limit", "1") == 0
    assert _counts(capsys.readouterr().out) == [
        "처리: 새 이름 1개 · 배정만 0개 · 다시 설명 0개",
        "남은 대기: 새 이름 1개 · 배정만 1개 · 다시 설명 1개",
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
    [([], "새로 배정할 기술 없음", ZERO), (None, "변경 없음", BEFORE)],
)
def test_assign_with_nothing_to_write_still_reports(env, capsys, rows, message, waiting):
    if rows is None:
        env["plan"] = AssignPlan(run_id=uuid.uuid4(), skipped=(("E1", "describe"),),
                                 skipped_keys=("e1", "e2", "e3", "e4"))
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
