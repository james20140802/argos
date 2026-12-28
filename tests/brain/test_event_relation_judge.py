"""이어진 사건 판정 — 프롬프트·응답 읽기·오케스트레이션·보고 문구 (ARG-342). DB·Ollama 없음."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from argos.brain import event_relation_judge as judge
from argos.brain import event_relation_store, event_relation_verdict_store as store
from argos.brain.event_relation_candidates import EventFeatures, eligible_pairs
from argos.brain.ollama_client import OllamaInfraError
from argos.config import EventDetectionConfig
from argos.models.event_relation import RelationVerdict

FOLLOWS = RelationVerdict.FOLLOWS
NOT_FOLLOWS = RelationVerdict.NOT_FOLLOWS
BASE = datetime(2026, 9, 1, tzinfo=timezone.utc)


def _answer(verdict: str, reason: str) -> str:
    return json.dumps({"verdict": verdict, "reason": reason}, ensure_ascii=False)


@pytest.mark.parametrize(
    "text, verdict, reason",
    [
        (_answer("SEQUEL", "인수가 승인됐다."), FOLLOWS, "인수가 승인됐다."),
        (_answer("UNRELATED", "다른 제품이다."), NOT_FOLLOWS, "다른 제품이다."),
        (_answer(" unrelated ", "회사만  \n 같다."), NOT_FOLLOWS, "회사만 같다."),
        ("```json\n" + _answer("SEQUEL", "판결이 나왔다.") + "\n```", FOLLOWS, "판결이 나왔다."),
        ("<think>UNRELATED?</think>\n" + _answer("Sequel", "출시됐다."), FOLLOWS, "출시됐다."),
    ],
)
def test_parse_answer_reads_verdict_and_reason(text, verdict, reason):
    assert judge.parse_answer(text) == (verdict, reason)


@pytest.mark.parametrize(
    "text",
    [
        "SEQUEL 이 아니다",
        "SEQUEL (not really, same company only)",
        "SEQUEL - This is not a sequel.",
        "SEQUEL\n이어지지 않는다.",
        "SEQUEL: false, different products",
        "",
        "SEQUEL",
        "SEQUEL\n인수가 승인됐다.",
        "NOT SEQUEL: x",
        "not a sequel",
        "SEQUEL? No, 다르다",
        "SEQUEL or UNRELATED",
        "UNRELATED\nIt is not a SEQUEL",
        "<think>SEQUEL</think>",
        "They follow. SEQUEL",
        "SEQUEL: not really",
        "SEQUEL이 아니다. 다른 일이다.",
        "SEQUEL 아님. 다른 일이다.",
        _answer("NOT SEQUEL", "x"),
        _answer("SEQUEL or UNRELATED", "x"),
        _answer("SEQUEL", "  "),
        _answer("SEQUEL", "..."),
        _answer("UNRELATED", "— !?"),
        '{"verdict": "SEQUEL"}',
        '{"reason": "x"}',
        '{"verdict": true, "reason": "x"}',
        '{"verdict": "SEQUEL", "reason": ["x"]}',
        "[" + _answer("SEQUEL", "x") + "]",
        _answer("SEQUEL", "x") + _answer("UNRELATED", "y"),
        _answer("SEQUEL", "x") + "\nActually it is not.",
        "Answer: " + _answer("SEQUEL", "x"),
    ],
)
def test_parse_answer_rejects_unreadable(text):
    assert judge.parse_answer(text) is None


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("인수가 승\x00인됐다.", "인수가 승인됐다."),
        ("판결\ud800이 나왔다.", "판결이 나왔다."),
        ("\x00 출시\x07\x1b\x7f\x9f됐다. \udfff", "출시됐다."),
        ("회사만\n\t같다.\r\n끝", "회사만 같다. 끝"),
        ("가족 \U0001F468\u200d\U0001F469 앱이 나왔다 \U0001F680", None),
        ("\x00" * 500 + "뒤의 글", "뒤의 글"),
    ],
    ids=["nul", "surrogate", "controls", "whitespace", "emoji", "cleaned-before-clip"],
)
def test_parse_answer_drops_unstorable_characters(reason, expected):
    answer = json.dumps({"verdict": "SEQUEL", "reason": reason})  # 이스케이프된 채로 온다

    assert judge.parse_answer(answer) == (FOLLOWS, expected or reason)


@pytest.mark.parametrize("reason", ["\x00", "\x00\ud800\x07 \n", "\udfff."])
def test_parse_answer_rejects_reason_with_nothing_storable(reason):
    assert judge.parse_answer(json.dumps({"verdict": "SEQUEL", "reason": reason})) is None


def test_parse_answer_clips_long_reason():
    assert len(judge.parse_answer(_answer("SEQUEL", "가" * 900))[1]) == 500


def test_response_schema_requires_enum_verdict_and_reason():
    schema = judge.response_schema()
    assert schema["type"] == "object"
    assert schema["required"] == ["verdict", "reason"]
    assert schema["properties"]["verdict"] == {
        "type": "string",
        "enum": ["SEQUEL", "UNRELATED"],
    }
    assert schema["properties"]["reason"] == {"type": "string"}


def test_prompt_contains_both_titles_summaries_dates_and_survives_braces():
    earlier = store.EventText("앞 {title}", "앞 요약 {0}", "2026-09-01")
    later = store.EventText("뒤 {}", "뒤\n\n요약 " + "x" * 900, "2026-09-05")

    prompt = judge.build_prompt(earlier, later, language="Korean")

    for part in ("앞 {title}", "앞 요약 {0}", "2026-09-01", "뒤 {}", "뒤 요약", "2026-09-05"):
        assert part in prompt
    assert "x" * 601 not in prompt
    assert "SEQUEL" in prompt and "UNRELATED" in prompt
    assert '{"verdict": "...", "reason": "..."}' in prompt
    assert "Korean" in prompt


# --- 오케스트레이션 ----------------------------------------------------------


def _event(n: int, *, day: float, vector=(1.0, 0.0)) -> EventFeatures:
    return EventFeatures(
        event_id=uuid.UUID(int=n),
        title=f"event {n}",
        occurred_at=BASE + timedelta(days=day),
        names=frozenset({"shared"}),
        centroid=vector,
    )


def _at(similarity: float) -> tuple[float, float]:
    """(1, 0)과의 코사인이 ``similarity``인 단위 벡터."""
    return (similarity, (1.0 - similarity**2) ** 0.5)


class _Client:
    def __init__(self, answers=None, default=_answer("SEQUEL", "이어진다.")):
        self.answers = list(answers or [])
        self.default = default
        self.queries: list[tuple[str, str, dict]] = []
        self.unloads: list[str] = []

    async def query(self, model_role, prompt, **kwargs):
        self.queries.append((model_role, prompt, kwargs))
        answer = self.answers.pop(0) if self.answers else self.default
        if isinstance(answer, BaseException):
            raise answer
        return answer

    async def unload(self, model_role):
        self.unloads.append(model_role)


class _Session:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def commit(self):
        return None


class _World:
    def __init__(self, monkeypatch):
        self.events: list[EventFeatures] = []
        self.unnamed: set[uuid.UUID] = set()
        self.saved: list[dict] = []
        self.save_error: Exception | None = None
        self.table = True
        self.loads = 0
        self.rows: dict[tuple[uuid.UUID, uuid.UUID], tuple[str, str, str]] = {}
        self.added_documents: dict[uuid.UUID, tuple[uuid.UUID, ...]] = {}

        async def _exists(session):
            return self.table

        async def _features(session):
            self.loads += 1
            return self.events

        async def _texts(session, ids):
            return {
                i: store.EventText(f"title-{i.int}", "요약", "2026-09-01")
                for i in ids
                if i not in self.unnamed
            }

        async def _members(session, ids):
            return {
                i: (uuid.UUID(int=1000 + i.int), *self.added_documents.get(i, ()))
                for i in ids
            }

        async def _keys(session, ids):
            return {
                pair: key
                for pair, key in self.rows.items()
                if pair[0] in ids and pair[1] in ids
            }

        async def _save(session, **kwargs):
            if self.save_error is not None:
                raise self.save_error
            self.saved.append(kwargs)
            self.rows[(kwargs["from_id"], kwargs["to_id"])] = (
                kwargs["model"],
                kwargs["prompt_version"],
                kwargs["input_sha"],
            )
            return True

        monkeypatch.setattr(store, "relation_table_exists", _exists)
        monkeypatch.setattr(store, "load_event_texts", _texts)
        monkeypatch.setattr(store, "load_member_ids", _members)
        monkeypatch.setattr(store, "load_verdict_keys", _keys)
        monkeypatch.setattr(store, "save_verdict", _save)
        monkeypatch.setattr(event_relation_store, "load_event_features", _features)

    def asked(self) -> list[tuple[uuid.UUID, uuid.UUID]]:
        return [(row["from_id"], row["to_id"]) for row in self.saved]

    async def run(self, client, **config):
        return await judge.judge_relations(
            _Session,
            config=EventDetectionConfig(**config),
            client=client,
            language="Korean",
        )


@pytest.fixture
def world(monkeypatch):
    return _World(monkeypatch)


def _five_pairs() -> list[EventFeatures]:
    """앞 사건 하나와 뒤 사건 다섯 — 뒤 사건끼리는 시각이 가까워 짝이 안 된다."""
    later = [_event(n, day=10 + n * 0.01, vector=_at(0.6)) for n in range(2, 7)]
    return [_event(1, day=0), *later]


async def test_asks_at_most_max_pairs_in_order_and_defers_rest(world):
    world.events = _five_pairs()
    expected = [
        (p.earlier.event_id, p.later.event_id)
        for p in eligible_pairs(world.events, min_gap_days=1.0, lookback_days=90.0)
    ]

    for _ in range(2):
        world.saved.clear()
        world.rows.clear()
        client = _Client()
        report = await world.run(client, relation_judge_max_pairs=2)
        assert world.asked() == expected[:2]
        assert (report.candidates, report.asked, report.deferred) == (5, 2, 3)
        assert len(client.queries) == 2


async def test_pairs_at_or_above_max_and_below_min_are_never_asked(world, monkeypatch):
    # 부동소수 오차 없이 경계값을 시험하려고 유사도를 직접 준다.
    from argos.brain import event_relation_candidates as candidates

    similarity = {2: 0.80, 3: 0.44, 4: 0.45}
    real = candidates.eligible_pairs

    def _fixed(events, **kwargs):
        return [
            candidates.RelationPair(
                p.earlier, p.later, similarity[p.later.event_id.int], p.shared_names
            )
            for p in real(events, **kwargs)
        ]

    monkeypatch.setattr(judge, "eligible_pairs", _fixed)
    world.events = [_event(1, day=0)] + [_event(n, day=10 + n * 0.01) for n in (2, 3, 4)]

    report = await world.run(_Client())

    assert world.asked() == [(uuid.UUID(int=1), uuid.UUID(int=4))]
    assert report.candidates == 1


async def test_same_time_pair_is_not_asked(world):
    world.events = [_event(1, day=0), _event(2, day=0, vector=_at(0.6))]
    client = _Client()

    report = await world.run(client, relation_min_gap_days=0.0)

    assert report.candidates == 0
    assert client.queries == []


async def test_unnamed_events_are_not_asked_and_do_not_use_the_cap(world):
    world.events = _five_pairs()
    order = [
        p.later.event_id
        for p in eligible_pairs(world.events, min_gap_days=1.0, lookback_days=90.0)
    ]
    world.unnamed = {order[0]}

    report = await world.run(_Client(), relation_judge_max_pairs=2)

    assert [to for _, to in world.asked()] == order[1:3]
    assert (report.candidates, report.unnamed, report.asked, report.deferred) == (5, 1, 2, 2)


async def test_unreadable_answer_saves_nothing(world):
    world.events = _five_pairs()[:2]
    client = _Client(["maybe"])

    report = await world.run(client)

    assert world.saved == []
    assert (report.asked, report.unreadable, report.failure) == (1, 1, None)


async def test_saved_row_carries_verdict_reason_model_version_and_sha(world):
    from argos.config import settings

    world.events = _five_pairs()[:2]

    report = await world.run(_Client([_answer("UNRELATED", "회사만 같다.")]))

    (row,) = world.saved
    assert row["verdict"] is NOT_FOLLOWS
    assert row["reasoning"] == "회사만 같다."
    assert row["model"] == settings.user.ollama.model_triage == report.model
    assert row["prompt_version"] == judge.PROMPT_VERSION
    assert row["input_sha"] == store.members_sha(
        [uuid.UUID(int=1001)], [uuid.UUID(int=1002)]
    )
    assert (report.follows, report.not_follows) == (0, 1)


async def test_infra_error_stops_keeps_saved_and_unloads(world):
    world.events = _five_pairs()
    client = _Client([_answer("SEQUEL", "이어진다."), OllamaInfraError("down")])

    report = await world.run(client)

    assert len(client.queries) == 2
    assert len(world.saved) == 1
    assert report.failure == "Ollama 연결 실패"
    assert (report.asked, report.follows) == (1, 1)
    assert client.unloads == ["small"]


def _infra_error(cause: Exception) -> OllamaInfraError:
    error = OllamaInfraError(str(cause))
    error.__cause__ = cause
    return error


def _candidate_order(world) -> list[tuple[uuid.UUID, uuid.UUID]]:
    return [
        (p.earlier.event_id, p.later.event_id)
        for p in eligible_pairs(world.events, min_gap_days=1.0, lookback_days=90.0)
    ]


def _slow() -> OllamaInfraError:
    return _infra_error(httpx.ReadTimeout("slow"))


def _pairs_of(count: int) -> list[EventFeatures]:
    later = [_event(n, day=10 + n * 0.01, vector=_at(0.6)) for n in range(2, count + 2)]
    return [_event(1, day=0), *later]


async def test_timed_out_pair_is_skipped_and_the_rest_are_asked(world):
    world.events = _five_pairs()
    client = _Client([_slow()])

    report = await world.run(client)

    assert len(client.queries) == 5
    assert world.asked() == _candidate_order(world)[1:]
    assert (report.asked, report.timed_out, report.failure) == (4, 1, None)


@pytest.mark.parametrize(
    "between", [_answer("SEQUEL", "이어진다."), "알 수 없는 답"], ids=["ok", "unreadable"]
)
async def test_timeouts_with_an_answer_between_do_not_stop(world, between):
    world.events = _five_pairs()
    client = _Client([_slow(), between, _slow()])

    report = await world.run(client)

    assert len(client.queries) == 5
    assert (report.asked, report.timed_out, report.failure) == (3, 2, None)


async def test_two_timeouts_in_a_row_stop(world):
    world.events = _five_pairs()
    client = _Client([_answer("SEQUEL", "이어진다."), _slow(), _slow()])

    report = await world.run(client)

    assert len(client.queries) == 3
    assert len(world.saved) == 1
    assert report.failure == "모델 응답 시간 초과"
    assert client.unloads == ["small"]


async def test_total_timeout_limit_stops(world):
    assert (judge.MAX_CONSECUTIVE_TIMEOUTS, judge.MAX_TOTAL_TIMEOUTS) == (2, 5)
    world.events = _pairs_of(12)
    ok = _answer("SEQUEL", "이어진다.")
    client = _Client([_slow(), ok] * 6)

    report = await world.run(client)

    assert len(client.queries) == 9  # 다섯 번째 시간 초과에서 멈춘다
    assert len(world.saved) == 4
    assert report.failure == "모델 응답 시간 초과"


async def test_members_are_loaded_before_texts(world, monkeypatch):
    # 사이에 문서가 붙으면 옛 해시가 남아 다시 묻는다(새 해시 아래 낡은 판정이 아니라).
    world.events = _five_pairs()
    order: list[str] = []
    for name in ("load_member_ids", "load_event_texts"):
        real = getattr(store, name)

        async def _spy(session, ids, name=name, real=real):
            order.append(name)
            return await real(session, ids)

        monkeypatch.setattr(store, name, _spy)

    await world.run(_Client())

    assert order == ["load_member_ids", "load_event_texts"]


# --- 재사용 (ARG-343) --------------------------------------------------------


async def test_second_run_asks_nothing_and_counts_reused(world):
    world.events = _five_pairs()
    first = await world.run(_Client())
    world.saved.clear()
    client = _Client()

    report = await world.run(client)

    assert (first.asked, first.reused) == (5, 0)
    assert (report.candidates, report.asked, report.reused) == (5, 0, 5)
    assert client.queries == [] and client.unloads == []


async def test_not_follows_verdict_is_reused(world):
    world.events = _five_pairs()[:2]
    await world.run(_Client([_answer("UNRELATED", "회사만 같다.")]))
    client = _Client()

    report = await world.run(client)

    assert client.queries == []
    assert report.reused == 1


async def test_added_document_reasks_only_pairs_of_that_event(world):
    world.events = _five_pairs()
    await world.run(_Client())
    world.saved.clear()
    changed = uuid.UUID(int=3)
    world.added_documents[changed] = (uuid.UUID(int=2000),)

    report = await world.run(_Client())

    assert world.asked() == [(uuid.UUID(int=1), changed)]
    assert (report.asked, report.reused) == (1, 4)


@pytest.mark.parametrize("changed", ["model", "prompt_version"])
async def test_changed_model_or_prompt_version_reasks(world, monkeypatch, changed):
    from argos.config import settings

    world.events = _five_pairs()
    await world.run(_Client())
    world.saved.clear()
    if changed == "model":
        monkeypatch.setattr(settings.user.ollama, "model_triage", "other-model")
    else:
        monkeypatch.setattr(judge, "PROMPT_VERSION", "test-next")

    report = await world.run(_Client())

    assert (report.asked, report.reused) == (5, 0)


async def test_reused_pairs_do_not_use_the_cap(world):
    world.events = _five_pairs()
    first = await world.run(_Client(), relation_judge_max_pairs=3)
    world.saved.clear()

    report = await world.run(_Client(), relation_judge_max_pairs=3)

    assert (first.asked, first.deferred) == (3, 2)
    assert world.asked() == _candidate_order(world)[3:]
    assert (report.asked, report.reused, report.deferred) == (2, 3, 0)


async def test_reask_failure_or_unreadable_keeps_old_row(world):
    world.events = _five_pairs()[:2]
    await world.run(_Client())
    rows = dict(world.rows)
    world.saved.clear()
    world.added_documents[uuid.UUID(int=2)] = (uuid.UUID(int=2000),)

    for answer in ("maybe", OllamaInfraError("down")):
        client = _Client([answer])
        await world.run(client)
        assert len(client.queries) == 1

    assert world.saved == []
    assert world.rows == rows


async def test_reused_pair_with_unnamed_event_counts_as_reused(world):
    world.events = _five_pairs()
    await world.run(_Client())
    world.unnamed = {uuid.UUID(int=2)}

    report = await world.run(_Client())

    assert (report.reused, report.unnamed, report.asked) == (5, 0, 0)


async def test_reversed_row_is_not_reused(world):
    world.events = _five_pairs()[:2]
    await world.run(_Client())
    ((from_id, to_id), key), = world.rows.items()
    world.rows = {(to_id, from_id): key}
    world.saved.clear()

    report = await world.run(_Client())

    assert world.asked() == [(from_id, to_id)]
    assert report.reused == 0


@pytest.mark.parametrize(
    "cause, reason",
    [
        (httpx.ReadTimeout("slow"), "모델 응답 시간 초과"),
        (httpx.ConnectTimeout("no route"), "Ollama 연결 실패"),
        (httpx.ConnectError("refused"), "Ollama 연결 실패"),
    ],
)
async def test_timeout_is_reported_apart_from_connection_failure(world, cause, reason):
    error = _infra_error(cause)
    world.events = _five_pairs()
    # 시간 초과는 두 번째에서 멈추고, 연결 실패는 첫 번째에서 멈춘다.
    client = _Client([error, error])

    report = await world.run(client)

    assert report.failure == reason
    assert len(client.queries) == (2 if reason == "모델 응답 시간 초과" else 1)
    assert client.unloads == ["small"]


async def test_save_error_is_reported_as_failure_and_unloads(world):
    world.events = _five_pairs()
    world.save_error = RuntimeError("disk full\n[SQL: ...]")
    client = _Client()

    report = await world.run(client)

    assert len(client.queries) == 1
    assert report.failure == "RuntimeError: disk full"
    assert report.follows == 0
    assert client.unloads == ["small"]


async def test_cancellation_is_not_swallowed_and_unloads(world):
    import asyncio

    world.events = _five_pairs()
    client = _Client([asyncio.CancelledError()])

    with pytest.raises(asyncio.CancelledError):
        await world.run(client)
    assert client.unloads == ["small"]


async def test_missing_table_reads_nothing_and_never_calls_model(world):
    world.table = False
    world.events = _five_pairs()
    client = _Client()

    report = await world.run(client)

    assert report.table_missing
    assert world.loads == 0
    assert client.queries == [] and client.unloads == []


async def test_client_is_created_once_and_only_when_asking(world, monkeypatch):
    from argos.brain import llm_client

    created: list[_Client] = []

    def _factory():
        created.append(_Client())
        return created[-1]

    monkeypatch.setattr(llm_client, "get_llm_client", _factory)

    await world.run(None)
    assert created == []

    world.events = _five_pairs()
    await world.run(None)
    assert len(created) == 1
    assert len(created[0].queries) == 5


async def test_no_pairs_never_touches_model(world):
    client = _Client()

    report = await world.run(client)

    assert report.candidates == 0
    assert client.queries == [] and client.unloads == []


async def test_queries_are_exclusive_small_role(world):
    world.events = _five_pairs()[:2]
    client = _Client()

    await world.run(client)

    ((role, _, kwargs),) = client.queries
    assert role == "small"
    assert kwargs == {
        "keep_alive": "2m",
        "temperature": 0.0,
        "think": False,
        "exclusive": True,
        "unload_after": False,
        "format": judge.response_schema(),
    }


def test_format_report_lines():
    report = judge.RelationJudgeReport(
        model="m", candidates=9, asked=5, follows=2, not_follows=2,
        unreadable=1, unnamed=3, deferred=1, elapsed_s=12.4, reused=4,
    )
    assert judge.format_report(report) == [
        "이어진 사건 판정: 후보 9쌍, 물음 5쌍, 재사용 4쌍",
        "  이어짐 2건, 이어지지 않음 2건, 알아볼 수 없는 답 1건",
        "  다음 실행으로 넘김 1쌍, 이름 대기 3쌍",
        "  모델 m, 12초",
    ]
    slow = judge.RelationJudgeReport(model="m", timed_out=1)
    assert judge.format_report(slow)[-1] == "  응답 시간 초과 1쌍은 다음 실행에서 다시 물음"
    stale = judge.RelationJudgeReport(model="m", stale=2)
    assert judge.format_report(stale)[-1] == "  그 사이 바뀐 사건 2쌍은 저장하지 않음"
    failed = judge.RelationJudgeReport(
        model="m", follows=1, not_follows=2, failure="Ollama 연결 실패"
    )
    assert judge.format_report(failed) == [
        "이어진 사건 판정: 실패 — Ollama 연결 실패 (저장 3건은 유지)"
    ]
    both = judge.RelationJudgeReport(model="m", timed_out=1, failure="모델 응답 시간 초과")
    assert judge.format_report(both) == [
        "이어진 사건 판정: 실패 — 모델 응답 시간 초과 (저장 0건은 유지)"
    ]
    assert judge.format_report(judge.RelationJudgeReport(model="m", table_missing=True)) == [
        "이어진 사건 판정: event_relations 표가 없어 건너뜀 — alembic upgrade head를 먼저 실행하세요"
    ]


def test_members_sha_depends_on_membership_not_order():
    a, b, c = (uuid.UUID(int=i) for i in (1, 2, 3))
    assert store.members_sha([a, b], [c]) == store.members_sha([b, a], [c])
    assert store.members_sha([a, b], [c]) != store.members_sha([a], [b, c])
    assert store.members_sha([a], [b]) != store.members_sha([b], [a])
    assert len(store.members_sha([a], [b])) == 64
