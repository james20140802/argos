"""후보 사건 쌍에 "이어진 사건인가"를 작은 모델에 묻는다 — ARG-342.

후보는 코드가 고른다(``event_relation_candidates``). 여기서는 구간 안의 쌍만 묻고,
저장된 판정과 모델·프롬프트 버전·소속 문서가 같은 쌍은 다시 묻지 않는다(ARG-343).
이어짐/이어지지 않음을 근거와 함께 저장한다. 사건을 합치거나 문서 구성을 바꾸지
않는다. 알아볼 수 없는 답은 아무것도 저장하지 않는다 — 잘못 이은 줄거리가 빠진
줄거리보다 나쁘다.
"""
from __future__ import annotations

import json
import logging
import time
import unicodedata
import uuid
from dataclasses import dataclass

import httpx

from argos.brain import event_relation_store, llm_client
from argos.brain import event_relation_verdict_store as store
from argos.brain._language import language_directive
from argos.brain.event_detail_schema import clean_raw
from argos.brain.event_relation_candidates import eligible_pairs, in_band
from argos.brain.ollama_client import OllamaInfraError
from argos.config import settings
from argos.models.event_relation import RelationVerdict

logger = logging.getLogger(__name__)

PROMPT_VERSION = "1"
"""프롬프트를 바꾸면 올린다 — 저장된 값과 다르면 옛 판정을 다시 묻는다(ARG-343)."""

SUMMARY_CHARS = 600
REASON_CHARS = 500
MAX_CONSECUTIVE_TIMEOUTS = 2
MAX_TOTAL_TIMEOUTS = 5

_PROMPT = """\
Two news events are shown with their dates. Decide whether the LATER event is a \
direct next development of the EARLIER one.

SEQUEL: the later event is the next step of that specific earlier event.
UNRELATED: they only share a company, field or topic, or the later one merely \
reports the same event again.

Examples:
- "A announces it will acquire B" then "Regulators approve A's acquisition of B" -> SEQUEL
- "C sues D over training data" then "Court rules in C v. D" -> SEQUEL
- "E releases model X" then "Model X tops a public benchmark" -> SEQUEL
- "E releases model X" then "E opens an office in Seoul" -> UNRELATED
- "E releases model X" then "Another outlet reports that E released model X" -> UNRELATED

EARLIER event
Date: {earlier_date}
Title: {earlier_title}
Summary: {earlier_summary}

LATER event
Date: {later_date}
Title: {later_title}
Summary: {later_summary}

Answer with exactly one JSON object and nothing else:
{{"verdict": "...", "reason": "..."}}
"verdict" is SEQUEL or UNRELATED, kept in English. "reason" is one sentence."""


def _squash(text: str) -> str:
    return " ".join(text.split())


def build_prompt(
    earlier: store.EventText, later: store.EventText, *, language: str
) -> str:
    # `str.format`은 인자 값의 중괄호를 다시 해석하지 않는다.
    prompt = _PROMPT.format(
        earlier_date=earlier.occurred_on,
        earlier_title=_squash(earlier.title),
        earlier_summary=_squash(earlier.summary)[:SUMMARY_CHARS],
        later_date=later.occurred_on,
        later_title=_squash(later.title),
        later_summary=_squash(later.summary)[:SUMMARY_CHARS],
    )
    return prompt + language_directive(language)


def _storable(text: str) -> str:
    """제어 문자(NUL 등)와 짝 없는 서로게이트를 뺀다 — DB에 저장할 수 없으면 실행이 멈춘다.

    줄바꿈·탭 같은 공백 문자는 남겨 ``_squash``가 빈칸으로 접게 한다.
    """
    return "".join(
        char
        for char in text
        if char.isspace() or unicodedata.category(char) not in ("Cc", "Cs")
    )


_WORDS = {"SEQUEL": RelationVerdict.FOLLOWS, "UNRELATED": RelationVerdict.NOT_FOLLOWS}


def response_schema() -> dict:
    """Ollama ``format``에 넘길 JSON schema. 최종 검증은 :func:`parse_answer`가 한다."""
    return {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": list(_WORDS)},
            "reason": {"type": "string"},
        },
        "required": ["verdict", "reason"],
    }


def parse_answer(text: str) -> tuple[RelationVerdict, str] | None:
    """``(판정, 근거)``. JSON 객체 하나가 아니면 None(= 아무것도 저장하지 않는다).

    자유 글은 읽지 않는다 — 부정 표현("SEQUEL 이 아니다")을 규칙으로 다 거를 수 없어
    "이어지지 않음"이 이어짐으로 저장된다. 남는 한계: 칸에는 SEQUEL을 넣고 근거에서
    스스로 뒤집는 답은 오독이 아니라 모델의 판정으로 받는다.
    """
    try:
        # 앞뒤에 글이 붙거나 객체가 둘이면 여기서 실패한다.
        payload = json.loads(clean_raw(text or ""))
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    word, reason = payload.get("verdict"), payload.get("reason")
    if not isinstance(word, str) or not isinstance(reason, str):
        return None
    verdict = _WORDS.get(word.strip().upper())
    reason = _squash(_storable(reason))[:REASON_CHARS]
    if verdict is None or not any(char.isalnum() for char in reason):
        return None
    return verdict, reason


@dataclass(frozen=True)
class RelationJudgeReport:
    model: str
    candidates: int = 0
    asked: int = 0
    follows: int = 0
    not_follows: int = 0
    unreadable: int = 0
    unnamed: int = 0
    stale: int = 0
    deferred: int = 0
    reused: int = 0  # 저장된 판정을 그대로 쓴 쌍
    timed_out: int = 0  # 응답 시간 초과로 건너뛴 쌍
    elapsed_s: float = 0.0
    table_missing: bool = False
    failure: str | None = None


def is_model_timeout(exc: Exception) -> bool:
    """모델 응답을 기다리다 시간이 넘었는지. 연결 자체의 시간 초과는 연결 실패다."""
    if not isinstance(exc, OllamaInfraError):
        return False
    cause = exc.__cause__
    return isinstance(cause, httpx.TimeoutException) and not isinstance(
        cause, httpx.ConnectTimeout
    )


def failure_reason(exc: Exception) -> str:
    """로그·보고에 쓰는 한 줄. SQL 오류의 긴 본문은 첫 줄만 남긴다."""
    if isinstance(exc, OllamaInfraError):
        if is_model_timeout(exc):
            return "모델 응답 시간 초과"
        return "Ollama 연결 실패"
    lines = str(exc).strip().splitlines()
    name = type(exc).__name__
    return f"{name}: {lines[0][:200]}" if lines else name


async def judge_relations(
    session_factory, *, config, client=None, language: str | None = None
) -> RelationJudgeReport:
    """구간 안 후보를 상한까지 묻고 판정마다 커밋한다. 재사용 쌍은 상한에 세지 않는다.

    첫 실패에서 멈춘다(연결이 끊겼으면 남은 쌍도 실패한다). 응답 시간 초과만 그 쌍을
    건너뛰고, 답 없이 ``MAX_CONSECUTIVE_TIMEOUTS``번 이어지거나 한 실행에서
    ``MAX_TOTAL_TIMEOUTS``번이 되면 멈춘다. 그때까지 저장한 판정은 남는다.
    세션은 읽기가 끝나면 닫아 모델을 기다리는 동안 트랜잭션을 잡지 않는다.
    """
    started = time.monotonic()
    model = settings.user.ollama.model_triage
    if language is None:
        language = settings.user.slack.summary_language or "English"

    async with session_factory() as session:
        if not await store.relation_table_exists(session):
            return RelationJudgeReport(model=model, table_missing=True)
        events = await event_relation_store.load_event_features(session)
        pairs = [
            pair
            for pair in in_band(
                eligible_pairs(
                    events,
                    min_gap_days=config.relation_min_gap_days,
                    lookback_days=config.relation_lookback_days,
                ),
                similarity_min=config.relation_similarity_min,
                similarity_max=config.relation_similarity_max,
            )
            # 상한과 같은 쌍은 같은 사건 쪽으로 보고, 같은 시각이면 방향을 모른다.
            if pair.similarity < config.relation_similarity_max
            and pair.earlier.occurred_at < pair.later.occurred_at
        ]
        ids: set[uuid.UUID] = {
            event.event_id for pair in pairs for event in (pair.earlier, pair.later)
        }
        # 문서 목록을 먼저 읽는다 — 사이에 문서가 붙으면 옛 해시가 남아 다시 묻게 된다.
        members = await store.load_member_ids(session, ids) if ids else {}
        texts = await store.load_event_texts(session, ids) if ids else {}
        verdict_keys = await store.load_verdict_keys(session, ids) if ids else {}

    shas = {
        (pair.earlier.event_id, pair.later.event_id): store.members_sha(
            members[pair.earlier.event_id], members[pair.later.event_id]
        )
        for pair in pairs
    }
    fresh = [
        pair
        for pair in pairs
        if verdict_keys.get((pair.earlier.event_id, pair.later.event_id))
        != (model, PROMPT_VERSION, shas[pair.earlier.event_id, pair.later.event_id])
    ]
    named = [
        pair
        for pair in fresh
        if pair.earlier.event_id in texts and pair.later.event_id in texts
    ]
    picked = named[: config.relation_judge_max_pairs]

    asked = unreadable = stale = timed_out = timeouts_in_a_row = 0
    saved = {RelationVerdict.FOLLOWS: 0, RelationVerdict.NOT_FOLLOWS: 0}
    failure: str | None = None
    attempted = False
    try:
        if picked and client is None:
            client = llm_client.get_llm_client()
        for pair in picked:
            from_id, to_id = pair.earlier.event_id, pair.later.event_id
            prompt = build_prompt(texts[from_id], texts[to_id], language=language)
            attempted = True
            try:
                answer = await client.query(
                    "small",
                    prompt,
                    keep_alive="2m",
                    temperature=0.0,
                    think=False,
                    exclusive=True,  # 짝 확인 모델 등이 남아 있으면 먼저 내린다
                    unload_after=False,
                    format=response_schema(),
                )
            except OllamaInfraError as exc:
                if not is_model_timeout(exc):
                    raise
                # 늘 느린 쌍이 있어도 뒤 쌍은 물어야 한다. 모델이 멎었으면 멈춘다.
                timed_out += 1
                timeouts_in_a_row += 1
                if (
                    timeouts_in_a_row >= MAX_CONSECUTIVE_TIMEOUTS
                    or timed_out >= MAX_TOTAL_TIMEOUTS
                ):
                    raise
                logger.warning("relation judge: timeout for %s/%s", from_id, to_id)
                continue
            timeouts_in_a_row = 0
            asked += 1
            parsed = parse_answer(answer)
            if parsed is None:
                unreadable += 1
                logger.info("relation judge: unreadable answer for %s/%s", from_id, to_id)
                continue
            verdict, reasoning = parsed
            async with session_factory() as session:
                written = await store.save_verdict(
                    session,
                    from_id=from_id,
                    to_id=to_id,
                    verdict=verdict,
                    reasoning=reasoning,
                    model=model,
                    prompt_version=PROMPT_VERSION,
                    input_sha=shas[from_id, to_id],
                )
                await session.commit()
            if written:
                saved[verdict] += 1
            else:
                stale += 1
    except Exception as exc:  # noqa: BLE001 — 교정 결과를 건드리지 않고 보고만 한다
        failure = failure_reason(exc)
        logger.warning("relation judge stopped: %s", failure)
    finally:
        if attempted:
            try:
                await client.unload("small")
            except Exception as exc:  # noqa: BLE001 — best-effort
                logger.warning("relation judge: unload failed: %s", exc)

    return RelationJudgeReport(
        model=model,
        candidates=len(pairs),
        asked=asked,
        follows=saved[RelationVerdict.FOLLOWS],
        not_follows=saved[RelationVerdict.NOT_FOLLOWS],
        unreadable=unreadable,
        unnamed=len(fresh) - len(named),
        stale=stale,
        deferred=len(named) - len(picked),
        reused=len(pairs) - len(fresh),
        timed_out=timed_out,
        elapsed_s=time.monotonic() - started,
        failure=failure,
    )


def format_report(report: RelationJudgeReport) -> list[str]:
    if report.table_missing:
        return [
            "이어진 사건 판정: event_relations 표가 없어 건너뜀 — "
            "alembic upgrade head를 먼저 실행하세요"
        ]
    if report.failure is not None:  # 실패는 한 줄만 남긴다
        kept = report.follows + report.not_follows
        return [f"이어진 사건 판정: 실패 — {report.failure} (저장 {kept}건은 유지)"]
    lines = [
        f"이어진 사건 판정: 후보 {report.candidates}쌍, 물음 {report.asked}쌍, "
        f"재사용 {report.reused}쌍",
        f"  이어짐 {report.follows}건, 이어지지 않음 {report.not_follows}건, "
        f"알아볼 수 없는 답 {report.unreadable}건",
        f"  다음 실행으로 넘김 {report.deferred}쌍, 이름 대기 {report.unnamed}쌍",
        f"  모델 {report.model}, {report.elapsed_s:.0f}초",
    ]
    if report.stale > 0:
        lines.append(f"  그 사이 바뀐 사건 {report.stale}쌍은 저장하지 않음")
    if report.timed_out > 0:
        lines.append(f"  응답 시간 초과 {report.timed_out}쌍은 다음 실행에서 다시 물음")
    return lines
