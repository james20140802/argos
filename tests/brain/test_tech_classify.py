"""자동 갈래 배정 LLM 단계 (ARG-313) — 가짜 LLM, DB/Ollama 불필요."""
from __future__ import annotations

import json
import uuid
from dataclasses import replace

import httpx
import pytest

from argos.brain import tech_classify
from argos.brain import taxonomy as tx
from argos.brain.ollama_client import LARGE_MODEL_TIMEOUT, OllamaInfraError
from argos.brain.tech_classify import (
    AssignFailure,
    AssignPlan,
    ExistingProfile,
    FailureReason,
    ScreenSignals,
    TargetInput,
    UnclassifiedReason,
    build_plan,
    describe_result,
    failure_label,
    leaves_of,
    size_suggestions,
    unclassified_label,
)
from argos.brain.tech_classify_store import NameRow, rows_after, select_targets
from argos.brain.tech_evidence import Neighbor
from argos.config import TaxonomyConfig
from argos.models.role_assignment import AssignmentSource
from argos.models.technology_profile import NotTechReason, TechVerdict

CFG = TaxonomyConfig()
TREE = tx.SPIKE_SEED
LEAVES = leaves_of(TREE)
CODING = next(lf for lf in LEAVES if lf.name.startswith("코딩 에이전트"))
SERVING = next(lf for lf in LEAVES if lf.name.startswith("모델 실행"))


class FakeLLM:
    """프롬프트 종류(설명/배정)와 이름으로 응답을 고른다. 호출을 기록한다."""

    def __init__(self, describe=None, assign=None):
        self.describe = describe or {}
        self.assign = assign or {}
        self.calls: list[tuple[str, str]] = []

    async def query(self, role, prompt, **kw):
        if prompt.startswith("Below are sentences"):
            name = prompt.split('mention "', 1)[1].split('"', 1)[0]
            self.calls.append(("describe", name))
            answer = self.describe[name]
            if isinstance(answer, Exception):
                raise answer
            return answer if isinstance(answer, str) else json.dumps(answer)
        name = prompt.split("Technology: ", 1)[1].split("\n", 1)[0]
        self.calls.append(("assign", name))
        answer = self.assign[name]
        if isinstance(answer, Exception):
            raise answer
        if callable(answer):
            answer = answer(prompt)
        return json.dumps(answer) if not isinstance(answer, str) else answer

    async def unload(self, role):
        pass


def _failed(plan):
    return [(f.display, f.stage) for f in plan.failures]


def target(display, *, sentences=3, neighbors=(), existing=None, needs=True, **sig):
    key = display.lower()
    signals = ScreenSignals(
        key=key, display=display, common=False, lowercase_ratio=0.0,
        is_vendor_root=False, ner_labels={},
    )
    for k, v in sig.items():
        signals = ScreenSignals(**{**signals.__dict__, k: v})
    return TargetInput(
        entity_id=f"id-{key}", key=key, display=display, doc_count=4,
        sentences=tuple(f"{display} sentence {i}." for i in range(sentences)),
        signals=signals, neighbors=tuple(neighbors), existing=existing,
        needs_describe=needs,
    )


TECH = {
    "is_technology": True, "not_tech_kind": "none", "enough": True,
    "kind": "coding agent", "one_liner": "Agent that writes code.",
    "description_ko": "코드를 작성하는 코딩 에이전트",
}


@pytest.mark.asyncio
async def test_technology_is_assigned_without_approval():
    llm = FakeLLM(describe={"Claude Code": TECH}, assign={"Claude Code": {"leaf_index": CODING.index, "reason": "codes"}})
    plan = await build_plan([target("Claude Code")], LEAVES, llm, CFG)
    (a,) = plan.assignments
    assert a.leaf_path == CODING.path
    assert a.evidence["llm_reason"] == "codes"
    assert a.evidence["description"] == "코드를 작성하는 코딩 에이전트"
    (p,) = plan.profiles
    assert p.verdict == TechVerdict.TECHNOLOGY and p.role_en == "Agent that writes code."


@pytest.mark.asyncio
async def test_enterprise_adoption_sentences_only_leave_it_unclassified():
    """GPT-6 Astra: 기업 도입 문장뿐 -> 설명 부족 -> 증거도 없으면 배정 질의 없이 미분류."""
    llm = FakeLLM(describe={"GPT-6 Astra": {**TECH, "enough": False, "kind": "model"}})
    plan = await build_plan([target("GPT-6 Astra")], LEAVES, llm, CFG)
    (a,) = plan.assignments
    assert a.branch_id is None and a.leaf_path is None
    assert a.unclassified_reason == UnclassifiedReason.INSUFFICIENT
    assert plan.profiles[0].verdict == TechVerdict.INSUFFICIENT
    assert plan.profiles[0].description is None  # 추측 설명은 저장하지 않는다
    assert llm.calls == [("describe", "GPT-6 Astra")]


@pytest.mark.asyncio
async def test_too_few_sentences_skips_the_llm():
    llm = FakeLLM()
    plan = await build_plan([target("Scion", sentences=2)], LEAVES, llm, CFG)
    assert llm.calls == []
    # 진짜 근거 부족은 인프라 실패와 달리 그대로 저장한다(문서가 늘면 다시 설명).
    assert plan.profiles[0].verdict == TechVerdict.INSUFFICIENT and plan.failures == ()
    assert plan.assignments[0].unclassified_reason == UnclassifiedReason.INSUFFICIENT


@pytest.mark.asyncio
async def test_insufficient_but_with_pattern_evidence_still_asks_for_a_branch():
    llm = FakeLLM(assign={"Scion": {"leaf_index": CODING.index, "reason": "listed with git"}})
    t = target("Scion", sentences=1, neighbors=[Neighbor("git", 2, ("Git, Scion",))])
    plan = await build_plan([t], LEAVES, llm, CFG, current={"git": CODING.path})
    (a,) = plan.assignments
    assert a.leaf_path == CODING.path
    assert a.evidence["neighbors"][0] == {
        "name": "git", "count": 2, "branch": CODING.path, "examples": ["Git, Scion"],
    }


@pytest.mark.asyncio
async def test_minus_one_means_unclassified():
    llm = FakeLLM(describe={"Foo": TECH}, assign={"Foo": {"leaf_index": -1, "reason": "none fit"}})
    plan = await build_plan([target("Foo")], LEAVES, llm, CFG)
    assert plan.assignments[0].unclassified_reason == UnclassifiedReason.NO_FIT


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [ConnectionError("ollama down"), TimeoutError(), "not json"])
async def test_describe_infra_failure_writes_nothing_and_is_retried(failure):
    """설명 LLM 일시 장애는 '근거 부족'이 아니다 — 프로필·배정을 쓰지 않아 기존 행이
    보존되고(설명·described_doc_count 미전진) 다음 실행에서 다시 대상이 된다."""

    llm = FakeLLM(describe={"Foo": failure, "Bar": TECH}, assign={"Bar": {"leaf_index": 0}})
    ex = ExistingProfile(TechVerdict.TECHNOLOGY, None, "agent", "기존 정상 설명", "Old role.", 4)
    plan = await build_plan(
        [target("Foo", existing=ex, needs=True), target("Bar")], LEAVES, llm, CFG
    )
    assert [p.key for p in plan.profiles] == ["bar"]  # Foo의 기존 설명을 덮어쓰지 않는다
    assert [a.key for a in plan.assignments] == ["bar"]
    assert _failed(plan) == [("Foo", "describe")]
    assert "LLM 실패로 건너뜀 1개" in "\n".join(plan.preview_lines())
    # 기존 행이 그대로면(문서 8 >= 4*2) 다음 선정에도 다시 들어간다.
    row = NameRow("id-foo", "foo", "Foo", 8, ex, None)
    assert [r.key for r, d in select_targets([row], CFG)] == ["foo"]
    # 새 이름이면 프로필이 없으니 자연히 다시 고른다.
    assert select_targets([NameRow("id-foo", "foo", "Foo", 3)], CFG)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [ConnectionError("ollama down"), "not json"])
async def test_assign_infra_failure_does_not_overwrite_existing_assignment(failure):
    llm = FakeLLM(describe={"Foo": TECH}, assign={"Foo": failure})
    plan = await build_plan([target("Foo")], LEAVES, llm, CFG, current={"foo": CODING.path})
    assert plan.assignments == ()  # 기존 Auto 배정을 미분류로 덮어쓰지 않는다
    assert _failed(plan) == [("Foo", "assign")]
    assert [f.key for f in plan.failures] == ["foo"]
    assert [p.key for p in plan.profiles] == ["foo"]  # 새 이름은 설명이 성공했으니 저장


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "existing, answer, current",
    [
        (ExistingProfile(TechVerdict.TECHNOLOGY, None, "k", "옛 설명", "r", 2), TECH, CODING.path),
        # 뜻이 여러 개였던 이름이 다시 설명에서는 그냥 근거 부족 — 증거가 있어 배정을 묻는다.
        (
            ExistingProfile(TechVerdict.INSUFFICIENT, None, None, None, None, 2,
                            ambiguous=True, meanings=("a", "b")),
            {**TECH, "enough": False},
            None,
        ),
    ],
)
async def test_redescribed_name_whose_assign_fails_is_retried(existing, answer, current):
    """설명(늘어난 문서 수 포함)만 저장하면 갈래가 안 바뀐 채 다시는 고르지 않는다."""
    llm = FakeLLM(describe={"Foo": answer}, assign={"Foo": ConnectionError("down")})
    t = target("Foo", existing=existing, neighbors=[Neighbor("git", 2, ())])
    plan = await build_plan([t], LEAVES, llm, CFG, current={"foo": current})
    assert plan.profiles == () and plan.assignments == ()
    assert _failed(plan) == [("Foo", "assign")]
    assert [f.key for f in plan.failures] == ["foo"]
    assert plan.is_empty  # 기존 행과 문서 수가 그대로 남는다
    row = NameRow("id-foo", "foo", "Foo", t.doc_count, existing, AssignmentSource.AUTO)
    assert [r.key for r, _d in select_targets([row], CFG)] == ["foo"]


@pytest.mark.asyncio
async def test_round_two_failure_keeps_round_one_result():
    state = {"n": 0}

    def codex(prompt):
        state["n"] += 1
        if state["n"] == 2:
            raise TimeoutError()
        return {"leaf_index": CODING.index}

    llm = FakeLLM(
        describe={"Codex": TECH, "Cursor": TECH},
        assign={"Codex": codex, "Cursor": {"leaf_index": CODING.index}},
    )
    plan = await build_plan(
        [target("Codex", neighbors=[Neighbor("cursor", 2, ())]), target("Cursor")], LEAVES, llm, CFG
    )
    by = {a.display: a for a in plan.assignments}
    assert by["Codex"].leaf_path == CODING.path and by["Codex"].evidence["round"] == 1
    assert plan.failures == ()


@pytest.mark.asyncio
async def test_screened_and_llm_rejected_names_are_not_assigned():
    llm = FakeLLM(describe={"Anthropic": {**TECH, "is_technology": False, "not_tech_kind": "company"}})
    plan = await build_plan(
        [target("AI", common=True), target("Anthropic")], LEAVES, llm, CFG
    )
    assert plan.assignments == ()
    assert plan.screened == (("AI", NotTechReason.COMMON), ("Anthropic", NotTechReason.VENDOR))
    assert {d for _e, d in plan.unassign} == {"AI", "Anthropic"}
    assert llm.calls == [("describe", "Anthropic")]  # AI는 LLM 없이 걸렸다


@pytest.mark.asyncio
async def test_second_round_requeries_only_names_whose_neighbors_moved():
    """Codex는 이웃(Cursor)의 갈래를 처음엔 모른다 -> Cursor가 배정되면 Codex만 다시 묻는다."""
    def codex(prompt):
        return {"leaf_index": CODING.index if "currently in" in prompt else SERVING.index}

    llm = FakeLLM(
        describe={"Codex": TECH, "Cursor": TECH, "DuckDB": TECH},
        assign={"Codex": codex, "Cursor": {"leaf_index": CODING.index}, "DuckDB": {"leaf_index": 0}},
    )
    targets = [
        target("Codex", neighbors=[Neighbor("cursor", 3, ())]),
        target("Cursor", neighbors=[]),
        target("DuckDB"),
    ]
    plan = await build_plan(targets, LEAVES, llm, CFG)
    assigns = [c for c in llm.calls if c[0] == "assign"]
    assert assigns == [("assign", "Codex"), ("assign", "Cursor"), ("assign", "DuckDB"), ("assign", "Codex")]
    by = {a.display: a for a in plan.assignments}
    assert by["Codex"].leaf_path == CODING.path
    assert by["Codex"].evidence["round"] == 2


@pytest.mark.asyncio
async def test_existing_profile_is_reused_without_describing_again():
    ex = ExistingProfile(TechVerdict.TECHNOLOGY, None, "database", "분석용 DB", "Analytical DB.", 3)
    llm = FakeLLM(assign={"DuckDB": {"leaf_index": 0}})
    plan = await build_plan([target("DuckDB", existing=ex, needs=False)], LEAVES, llm, CFG)
    assert llm.calls == [("assign", "DuckDB")]
    assert plan.profiles == ()  # 설명을 다시 쓰지 않는다
    assert plan.assignments[0].evidence["description"] == "분석용 DB"


def test_preview_lists_branches_unclassified_and_screened():
    import asyncio

    llm = FakeLLM(describe={"Claude Code": TECH}, assign={"Claude Code": {"leaf_index": CODING.index}})
    plan = asyncio.run(
        build_plan([target("Claude Code"), target("AI", common=True), target("Scion", sentences=1)], LEAVES, llm, CFG)
    )
    text = "\n".join(plan.preview_lines())
    assert CODING.path in text and "Claude Code — 코드를 작성하는 코딩 에이전트" in text
    assert "미분류 1개" in text and "Scion (InsufficientEvidence)" in text
    assert "AI (Common)" in text


def test_size_suggestion_only_suggests():
    cfg = TaxonomyConfig(split_suggest_size=3, split_suggest_ratio=0.9)
    out = size_suggestions({"A > 코딩": 4, "A > 모델": 2}, cfg)
    assert len(out) == 1 and "코딩" in out[0] and "taxonomy split" in out[0]
    out = size_suggestions({"A > 코딩": 5, "A > 모델": 1, "B > x": 1}, TaxonomyConfig())
    assert out and "71%" in out[0]  # 전체의 30% 초과


@pytest.mark.asyncio
async def test_names_rejected_in_this_run_are_dropped_from_neighbor_evidence():
    seen = []

    def gpt(prompt):
        seen.append(prompt)
        return {"leaf_index": 0}

    llm = FakeLLM(
        describe={
            "OpenAI": {**TECH, "is_technology": False, "not_tech_kind": "company"},
            "GPT-6 Astra": TECH,
        },
        assign={"GPT-6 Astra": gpt},
    )
    targets = [
        target("OpenAI"),
        target("GPT-6 Astra", neighbors=[Neighbor("openai", 3, ()), Neighbor("opus 5.5", 3, ())]),
    ]
    plan = await build_plan(targets, LEAVES, llm, CFG)
    assert "with openai" not in seen[0] and "with opus 5.5" in seen[0]
    (a,) = plan.assignments
    assert [n["name"] for n in a.evidence["neighbors"]] == ["opus 5.5"]


def test_prefer_full_name_over_fragment():
    from argos.brain.tech_classify_store import prefer_full_name

    texts = ["GPT-6 Astra beats GPT-6 Astra mini. Also 6 Astra alone once."]
    assert prefer_full_name("6 Astra", ["GPT-6 Astra"], texts) == "GPT-6 Astra"
    # 긴 표기가 드물면(조각의 절반 미만) 바꾸지 않는다.
    texts = ["Claude Code is great. Claude Code again. Claude Code CLI once. Claude Code more."]
    assert prefer_full_name("Claude Code", ["Claude Code CLI"], texts) == "Claude Code"


# --- ARG-355: 뜻이 여러 개인 이름 -------------------------------------- #
MONITOR = {**TECH, "kind": "monitoring tool"}
CLUSTER = {**TECH, "kind": "GPU supercluster"}
NOT_TECH = {**TECH, "is_technology": False, "not_tech_kind": "generic"}
MEANINGS = ["monitoring tool", "GPU supercluster"]


def test_describe_result_reads_fenced_array_as_multiple_meanings():
    raw = f"```json\n{json.dumps([MONITOR, CLUSTER], indent=2)}\n```\nThe name is used for two things."
    data = describe_result(raw)
    assert data["multiple_meanings"] is True
    assert data["meanings"] == MEANINGS


def test_describe_result_reads_consecutive_objects_like_an_array():
    raw = f"{json.dumps(MONITOR)}\n{json.dumps(CLUSTER)}"
    assert describe_result(raw) == describe_result(json.dumps([MONITOR, CLUSTER]))
    assert describe_result(raw)["meanings"] == MEANINGS


@pytest.mark.parametrize(
    "raw",
    [
        json.dumps([TECH]),
        json.dumps(TECH) + "\nThat is my answer [see above].",
        "<think>{maybe</think>\n" + json.dumps(TECH),
    ],
)
def test_describe_result_reads_a_single_object(raw):
    assert describe_result(raw) == TECH


def test_describe_result_array_of_non_technologies_is_not_ambiguous():
    data = describe_result(json.dumps([NOT_TECH, {**NOT_TECH, "kind": "principle"}]))
    assert data["is_technology"] is False
    assert not data.get("multiple_meanings")


def test_describe_result_meanings_are_cleaned():
    items = [{"is_technology": True, "kind": "x" * 200}, {"one_liner": "A thing."},
             {"kind": "x" * 200}, {"kind": ""}]
    items += [{"kind": f"k{i}"} for i in range(9)]
    assert describe_result(json.dumps(items))["meanings"] == ["x" * 120, "A thing.", "k0", "k1", "k2"]


@pytest.mark.parametrize(
    "raw",
    [
        "[" + json.dumps(MONITOR) + ', {"is_tech',
        json.dumps(MONITOR) + '\n{"is_tech',
        "[]",
        "not json",
        "",
    ],
)
def test_describe_result_unreadable(raw):
    assert describe_result(raw) is None


def test_unclassified_label():
    reason = UnclassifiedReason.AMBIGUOUS
    assert reason == "MultipleMeanings"
    head = "MultipleMeanings — 뜻이 여러 개라 하나로 정할 수 없음"
    assert unclassified_label(reason) == head
    assert unclassified_label(reason, ["a", "b"]) == head + ": a / b"
    assert unclassified_label(UnclassifiedReason.NO_FIT, ["a"]) == "NoFittingBranch"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,answer",
    [
        ("Prometheus", [MONITOR, CLUSTER]),
        ("Engine", [MONITOR, CLUSTER]),
        ("Prometheus", {**TECH, "multiple_meanings": True, "meanings": MEANINGS}),
    ],
)
async def test_multiple_meanings_stay_unclassified_with_a_reason(name, answer):
    llm = FakeLLM(describe={name: answer})
    t = target(name, neighbors=[Neighbor("git", 2, ())])
    plan = await build_plan([t], LEAVES, llm, CFG, current={"git": CODING.path})
    assert llm.calls == [("describe", name)]  # 이웃 증거가 있어도 배정을 묻지 않는다
    (p,) = plan.profiles
    assert p.verdict == TechVerdict.INSUFFICIENT and p.ambiguous
    assert (p.kind, p.description, p.role_en) == (None, None, None)
    (a,) = plan.assignments
    assert a.branch_id is None
    assert a.unclassified_reason == UnclassifiedReason.AMBIGUOUS
    assert a.evidence["meanings"] == MEANINGS
    assert plan.failures == ()
    label = unclassified_label(UnclassifiedReason.AMBIGUOUS, MEANINGS)
    assert f"{name} ({label})" in "\n".join(plan.preview_lines())


@pytest.mark.asyncio
async def test_multiple_non_technology_meanings_are_screened():
    llm = FakeLLM(describe={"value": [NOT_TECH, {**NOT_TECH, "kind": "principle"}]})
    plan = await build_plan([target("value")], LEAVES, llm, CFG)
    assert plan.screened == (("value", NotTechReason.GENERIC),)
    assert plan.profiles[0].verdict == TechVerdict.NOT_TECHNOLOGY
    assert not plan.profiles[0].ambiguous and plan.assignments == ()


@pytest.mark.asyncio
async def test_stored_ambiguous_profile_stays_unclassified_when_reused():
    ex = ExistingProfile(TechVerdict.INSUFFICIENT, None, None, None, None, 4,
                         ambiguous=True, meanings=tuple(MEANINGS))
    llm = FakeLLM()
    t = target("Prometheus", existing=ex, needs=False, neighbors=[Neighbor("git", 2, ())])
    plan = await build_plan([t], LEAVES, llm, CFG, current={"git": CODING.path})
    assert llm.calls == [] and plan.profiles == ()
    (a,) = plan.assignments
    assert a.unclassified_reason == UnclassifiedReason.AMBIGUOUS
    assert a.evidence["meanings"] == MEANINGS


NORMAL = ExistingProfile(TechVerdict.TECHNOLOGY, None, "agent", "기존 정상 설명", "Old role.", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer,sentences,why",
    [
        ({**TECH, "enough": False}, 3, "근거 부족"),
        ([MONITOR, CLUSTER], 3, unclassified_label(UnclassifiedReason.AMBIGUOUS, MEANINGS)),
        (None, 2, "근거 부족"),
    ],
)
async def test_normal_description_is_kept_when_redescribe_is_insufficient(answer, sentences, why):
    llm = FakeLLM(describe={"Foo": answer})
    t = target("Foo", existing=NORMAL, needs=True, sentences=sentences,
               neighbors=[Neighbor("git", 2, ())])
    plan = await build_plan([t], LEAVES, llm, CFG, current={"foo": CODING.path})
    assert plan.assignments == () and plan.unassign == ()
    (p,) = plan.profiles
    assert p.keep_existing and not p.ambiguous
    assert p.verdict == TechVerdict.TECHNOLOGY
    assert (p.kind, p.description, p.role_en) == ("agent", "기존 정상 설명", "Old role.")
    assert p.described_doc_count == t.doc_count
    assert plan.kept == (("Foo", why),)
    out = "\n".join(plan.preview_lines())
    assert "기존 설명과 갈래를 유지한 이름 1개" in out and f"Foo ({why})" in out
    assert not plan.is_empty


@pytest.mark.asyncio
async def test_kept_description_without_an_assignment_is_still_assigned():
    llm = FakeLLM(describe={"Foo": {**TECH, "enough": False}},
                  assign={"Foo": {"leaf_index": CODING.index}})
    plan = await build_plan([target("Foo", existing=NORMAL)], LEAVES, llm, CFG, current={})
    (a,) = plan.assignments
    assert a.leaf_path == CODING.path
    assert a.evidence["description"] == "기존 정상 설명" and a.evidence["kind"] == "agent"
    assert plan.profiles[0].keep_existing


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "existing",
    [
        ExistingProfile(TechVerdict.NOT_TECHNOLOGY, NotTechReason.LLM, None, "d", "r", 2),
        ExistingProfile(TechVerdict.INSUFFICIENT, None, None, None, None, 2),
    ],
)
async def test_nothing_to_keep_behaves_as_before(existing):
    llm = FakeLLM(describe={"Foo": {**TECH, "enough": False}})
    plan = await build_plan([target("Foo", existing=existing)], LEAVES, llm, CFG,
                            current={"foo": None})
    assert plan.kept == ()
    assert not plan.profiles[0].keep_existing
    assert plan.assignments[0].unclassified_reason == UnclassifiedReason.INSUFFICIENT


_AGENT = {"is_technology": True, "kind": "coding agent"}


@pytest.mark.parametrize(
    "raw",
    [
        json.dumps([_AGENT, {**_AGENT, "kind": "Coding Agent"}]),
        f"{json.dumps(_AGENT)}\nCorrected:\n{json.dumps(_AGENT)}",
        json.dumps([{"is_technology": False, "not_tech_kind": "company", "kind": "company"}, _AGENT]),
        json.dumps([_AGENT, {"is_technology": False, "not_tech_kind": "organization", "kind": "lab"}]),
    ],
)
def test_describe_result_one_distinct_meaning_is_not_ambiguous(raw):
    got = describe_result(raw)
    assert got == {**_AGENT, "multiple_meanings": False}


@pytest.mark.parametrize("other", ["person", "place", "generic"])
def test_describe_result_technology_and_non_company_thing_stays_ambiguous(other):
    got = describe_result(
        json.dumps([_AGENT, {"is_technology": False, "not_tech_kind": other, "kind": other}])
    )
    assert got["multiple_meanings"] is True
    assert got["meanings"] == ["coding agent", other]


def test_describe_result_items_without_meaning_text_stay_ambiguous():
    got = describe_result(json.dumps([{"is_technology": True}, {"is_technology": True}]))
    assert got["multiple_meanings"] is True and got["meanings"] == []


@pytest.mark.asyncio
async def test_preview_skipped_heading_only_promises_no_assignment():
    llm = FakeLLM(describe={"Foo": TECH}, assign={"Foo": ConnectionError("down")})
    plan = await build_plan([target("Foo")], LEAVES, llm, CFG)
    assert "LLM 실패로 건너뜀 1개 (배정은 쓰지 않음 — 다음 실행에서 다시 시도):" in plan.preview_lines()


# --- 시간 상한 (ARG-357) ----------------------------------------------- #
class Clock:
    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now


class TimedLLM(FakeLLM):
    """호출마다 시계를 ``cost``초 돌린다. 받은 kwargs를 남긴다."""

    def __init__(self, clock, cost=10.0, **kw):
        super().__init__(**kw)
        self.clock, self.cost, self.kwargs = clock, cost, []

    async def query(self, role, prompt, **kw):
        self.kwargs.append(kw)
        self.clock.now += self.cost
        return await super().query(role, prompt, **kw)


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(tech_classify, "time", c)
    return c


def _many(n):
    names = [f"Tool{i}" for i in range(n)]
    return names, {name: TECH for name in names}, {name: {"leaf_index": 0} for name in names}


_EX = ExistingProfile(TechVerdict.TECHNOLOGY, None, "k", "옛 설명", "Old role.", 2)


@pytest.mark.asyncio
async def test_no_deadline_passes_no_timeout(clock):
    llm = TimedLLM(clock, describe={"Foo": TECH}, assign={"Foo": {"leaf_index": 0}})
    plan = await build_plan([target("Foo")], LEAVES, llm, CFG)
    assert plan.deferred == () and plan.deferred_keys == ()
    assert llm.kwargs == [
        {"keep_alive": "10m", "num_ctx": CFG.num_ctx, "think": False, "temperature": 0}
    ] * 2


@pytest.mark.asyncio
async def test_past_deadline_calls_nothing_and_defers(clock):
    llm = TimedLLM(clock)
    targets = [target("Foo"), target("AI", common=True), target("Scion", sentences=1)]
    plan = await build_plan(targets, LEAVES, llm, CFG, deadline=clock.now - 1)
    assert llm.calls == [] and plan.llm_calls == 0
    assert plan.is_empty and plan.failures == ()
    assert plan.deferred == ("Foo", "AI", "Scion")
    assert plan.deferred_keys == ("foo", "ai", "scion")


@pytest.mark.asyncio
async def test_reused_profile_is_not_deferred_at_the_describe_stage(clock):
    llm = TimedLLM(clock)
    ambiguous = replace(_EX, verdict=TechVerdict.INSUFFICIENT, ambiguous=True)
    t = target("Foo", existing=ambiguous, needs=False)
    plan = await build_plan([t], LEAVES, llm, CFG, deadline=clock.now - 1)
    assert plan.deferred == () and llm.calls == []
    assert [a.key for a in plan.assignments] == ["foo"]


@pytest.mark.asyncio
async def test_describing_stops_at_the_midpoint_so_described_names_get_assigned(clock):
    names, describe, assign = _many(10)
    llm = TimedLLM(clock, describe=describe, assign=assign)
    plan = await build_plan(
        [target(n) for n in names], LEAVES, llm, CFG, deadline=clock.now + 100
    )
    assert [c for c in llm.calls if c[0] == "describe"] == [("describe", n) for n in names[:5]]
    assert [a.display for a in plan.assignments] == names[:5]
    assert [p.display for p in plan.profiles] == names[:5]  # 설명 못 한 이름은 프로필도 없다
    assert plan.deferred == tuple(names[5:]) and plan.failures == ()


@pytest.mark.asyncio
async def test_unassigned_names_past_the_deadline_wait_without_failing(clock):
    class SlowAssign(TimedLLM):
        async def query(self, role, prompt, **kw):
            self.cost = 1 if prompt.startswith("Below are sentences") else 100
            return await super().query(role, prompt, **kw)

    llm = SlowAssign(
        clock, describe={"First": TECH, "New": TECH, "Old": TECH},
        assign={"First": {"leaf_index": 0}},
    )
    targets = [target("First"), target("New"), target("Old", existing=_EX)]
    plan = await build_plan(
        targets, LEAVES, llm, CFG, current={"old": CODING.path}, deadline=clock.now + 60
    )
    assert [a.key for a in plan.assignments] == ["first"]
    assert plan.deferred == ("New", "Old") and plan.deferred_keys == ("new", "old")
    assert plan.failures == ()
    # 새 이름은 설명을 저장하고, 배정이 있는 다시 설명한 이름은 버려 다음에 다시 고른다.
    assert [p.key for p in plan.profiles] == ["first", "new"]


@pytest.mark.asyncio
async def test_round_two_not_made_in_time_keeps_round_one(clock):
    llm = TimedLLM(
        clock, describe={"Codex": TECH, "Cursor": TECH},
        assign={"Codex": {"leaf_index": 0}, "Cursor": {"leaf_index": 0}},
    )
    targets = [target("Codex", neighbors=[Neighbor("cursor", 3, ())]), target("Cursor")]
    plan = await build_plan(targets, LEAVES, llm, CFG, deadline=clock.now + 40)
    assert len(llm.calls) == 4  # 설명 2 + 라운드1 2, 라운드2는 시간 없음
    assert plan.deferred == () and plan.failures == ()
    assert [a.evidence["round"] for a in plan.assignments] == [1, 1]


@pytest.mark.asyncio
async def test_round_one_failure_stays_a_failure_when_retry_is_out_of_time(clock):
    llm = TimedLLM(
        clock, describe={"Codex": TECH, "Cursor": TECH},
        assign={"Codex": ConnectionError("down"), "Cursor": {"leaf_index": 0}},
    )
    targets = [target("Codex", neighbors=[Neighbor("cursor", 3, ())]), target("Cursor")]
    plan = await build_plan(targets, LEAVES, llm, CFG, deadline=clock.now + 40)
    assert _failed(plan) == [("Codex", "assign")] and plan.deferred == ()


@pytest.mark.asyncio
async def test_call_timeout_is_capped_by_the_time_left(clock):
    llm = TimedLLM(clock, describe={"Foo": TECH}, assign={"Foo": {"leaf_index": 0}})
    await build_plan([target("Foo")], LEAVES, llm, CFG, deadline=clock.now + 100)
    assert [kw["timeout"] for kw in llm.kwargs] == [100, 90]
    llm.kwargs.clear()
    await build_plan([target("Foo")], LEAVES, llm, CFG, deadline=clock.now + 10_000)
    assert [kw["timeout"] for kw in llm.kwargs] == [LARGE_MODEL_TIMEOUT] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["describe", "assign"])
async def test_call_cut_short_by_the_deadline_is_deferred_not_failed(clock, stage):
    answers = {"describe": {"Foo": TECH}, "assign": {"Foo": {"leaf_index": 0}}}
    answers[stage] = {"Foo": TimeoutError()}

    class Cut(TimedLLM):
        async def query(self, role, prompt, **kw):
            is_stage = prompt.startswith("Below are sentences") == (stage == "describe")
            self.cost = kw["timeout"] if is_stage else 1
            return await super().query(role, prompt, **kw)

    llm = Cut(clock, **answers)
    plan = await build_plan([target("Foo")], LEAVES, llm, CFG, deadline=clock.now + 100)
    assert plan.deferred == ("Foo",) and plan.failures == ()
    assert plan.llm_calls == (1 if stage == "describe" else 2)


@pytest.mark.asyncio
async def test_call_that_fails_with_time_left_is_still_skipped(clock):
    llm = TimedLLM(clock, describe={"Foo": ConnectionError("down")})
    plan = await build_plan([target("Foo")], LEAVES, llm, CFG, deadline=clock.now + 100)
    assert _failed(plan) == [("Foo", "describe")] and plan.deferred == ()


def test_preview_lists_deferred_names():
    plan = AssignPlan(run_id=uuid.uuid4(), deferred=("A", "B", "C"), deferred_keys=("a", "b", "c"))
    lines = plan.preview_lines(sample=2)
    head = "시간 상한으로 이번에 다루지 못한 이름 3개 (실패가 아님 — 다음 실행에서 이어서):"
    assert lines[lines.index(head) + 1 :] == ["  - A", "  - B", "  … 외 1개"]
    assert not any("시간 상한" in x for x in AssignPlan(run_id=uuid.uuid4()).preview_lines())


# --- ARG-358: 실패 이유 ----------------------------------------------- #
def _infra(cause):
    exc = OllamaInfraError(str(cause))
    exc.__cause__ = cause
    return exc


_REQ = httpx.Request("POST", "http://ollama")
_FAILURES = [
    (_infra(httpx.ReadTimeout("slow")), FailureReason.TIMEOUT),
    (_infra(httpx.ConnectTimeout("slow")), FailureReason.TIMEOUT),
    (_infra(httpx.ConnectError("down")), FailureReason.CONNECTION),
    (
        _infra(httpx.HTTPStatusError("500", request=_REQ, response=httpx.Response(500))),
        FailureReason.MODEL_ERROR,
    ),
    (RuntimeError("boom"), FailureReason.MODEL_ERROR),
    ("not json", FailureReason.UNREADABLE),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, reason", _FAILURES)
@pytest.mark.parametrize("stage", ["describe", "assign"])
async def test_failure_carries_its_reason(stage, answer, reason):
    answers = {"describe": {"Foo": TECH}, "assign": {"Foo": {"leaf_index": 0}}}
    answers[stage] = {"Foo": answer}
    plan = await build_plan([target("Foo")], LEAVES, FakeLLM(**answers), CFG)
    assert plan.failures == (AssignFailure("foo", "Foo", stage, reason),)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second, want",
    [
        (RuntimeError("boom"), (AssignFailure("codex", "Codex", "assign", FailureReason.MODEL_ERROR),)),
        ({"leaf_index": 0}, ()),
    ],
)
async def test_assign_failing_round_one_counts_only_if_the_last_round_fails_too(second, want):
    answers = iter(["not json", second])

    def codex(_prompt):
        got = next(answers)
        if isinstance(got, Exception):
            raise got
        return got

    llm = FakeLLM(
        describe={"Codex": TECH, "Cursor": TECH},
        assign={"Codex": codex, "Cursor": {"leaf_index": CODING.index}},
    )
    plan = await build_plan(
        [target("Codex", neighbors=[Neighbor("cursor", 2, ())]), target("Cursor")], LEAVES, llm, CFG
    )
    assert plan.failures == want


@pytest.mark.parametrize(
    "reason, label",
    [
        (FailureReason.TIMEOUT, "시간 초과(일시 장애)"),
        (FailureReason.CONNECTION, "연결 오류(일시 장애)"),
        (FailureReason.MODEL_ERROR, "모델 오류(일시 장애)"),
        (FailureReason.UNREADABLE, "읽을 수 없는 응답"),
    ],
)
def test_failure_labels_and_preview_line(reason, label):
    assert failure_label(reason) == label
    plan = AssignPlan(run_id=uuid.uuid4(), failures=(AssignFailure("foo", "Foo", "describe", reason),))
    assert f"  - Foo (설명 단계, {label})" in plan.preview_lines()


# --- 최종 리뷰: 떼어낸 이름·여러 뜻 답 ---------------------------------- #
@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["failure", "deferral"])
async def test_detached_one_doc_name_stays_a_target_when_not_assigned(clock, how):
    """문서 1개짜리 떼어낸 이름은 설명만 저장되면 다시는 고르지 않는다."""

    class SlowAssign(TimedLLM):
        async def query(self, role, prompt, **kw):
            self.cost = 1 if prompt.startswith("Below are sentences") else 100
            return await super().query(role, prompt, **kw)

    answer = ConnectionError("down") if how == "failure" else {"leaf_index": 0}
    llm = SlowAssign(
        clock, describe={"First": TECH, "Solo": TECH},
        assign={"First": {"leaf_index": 0}, "Solo": answer},
    )
    solo = NameRow("id-solo", "solo", "Solo", 1, detached=True)
    targets = [replace(target("Solo"), doc_count=1)]
    deadline = None
    if how == "deferral":
        targets.insert(0, target("First"))
        deadline = clock.now + 60
    assert [r.key for r, _d in select_targets([solo], CFG)] == ["solo"]
    plan = await build_plan(targets, LEAVES, llm, CFG, current={}, deadline=deadline)
    if how == "failure":
        assert _failed(plan) == [("Solo", "assign")]
    else:
        assert plan.deferred == ("Solo",) and plan.failures == ()
    assert "solo" not in [p.key for p in plan.profiles]
    after = rows_after([solo], plan)
    assert [r.key for r, _d in select_targets(after, CFG)] == ["solo"]


@pytest.mark.asyncio
async def test_new_name_with_enough_documents_keeps_its_description_when_assign_fails():
    llm = FakeLLM(describe={"Foo": TECH}, assign={"Foo": ConnectionError("down")})
    t = replace(target("Foo"), doc_count=CFG.min_documents)
    plan = await build_plan([t], LEAVES, llm, CFG, current={})
    assert [p.key for p in plan.profiles] == ["foo"]


_FLAGGED = {**_AGENT, "multiple_meanings": True}


@pytest.mark.parametrize(
    "items, meanings",
    [
        (  # 뜻 객체마다 자기 meanings
            [{**_FLAGGED, "meanings": ["editor", "cluster"]},
             {**_FLAGGED, "meanings": ["cluster", "monitor"]}],
            ["editor", "cluster", "monitor"],
        ),
        (  # 종류가 같고 meanings가 없으면 한 줄 설명으로 구분
            [{**_FLAGGED, "one_liner": "Writes code."},
             {**_FLAGGED, "one_liner": "Reviews code.", "meanings": []}],
            ["Writes code.", "Reviews code."],
        ),
        (  # 회사 항목이 곁에 있어도 합치지 않는다
            [_FLAGGED, {"is_technology": False, "not_tech_kind": "company", "kind": "company"}],
            ["coding agent", "company"],
        ),
    ],
    ids=["own-meanings", "same-kind", "with-company"],
)
def test_describe_result_explicit_multiple_meanings_is_never_collapsed(items, meanings):
    got = describe_result(json.dumps(items))
    assert got["multiple_meanings"] is True
    assert got["meanings"] == meanings


def test_preview_cuts_failure_and_deferred_names():
    deferred = tuple(f"D{i:02d}" for i in range(25))
    failures = tuple(
        AssignFailure(f"f{i:02d}", f"F{i:02d}", "assign", FailureReason.TIMEOUT)
        for i in range(25)
    )
    plan = AssignPlan(run_id=uuid.uuid4(), deferred=deferred, failures=failures)
    for sample, shown in ((None, 20), (100, 20), (2, 2)):
        lines = plan.preview_lines(sample=sample)
        assert sum(x.startswith("  - D") for x in lines) == shown, sample
        assert sum(x.startswith("  - F") for x in lines) == shown, sample
        assert lines.count(f"  … 외 {25 - shown}개") == 2, sample
    text = "\n".join(plan.preview_lines())
    assert "LLM 실패로 건너뜀 25개" in text and "다루지 못한 이름 25개" in text
