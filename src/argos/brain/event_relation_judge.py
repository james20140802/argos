"""후보 사건 쌍에 "이어진 사건인가"를 작은 모델에 묻는다 — ARG-342.

후보는 코드가 고른다(``event_relation_candidates``). 여기서는 구간 안의 쌍만 묻고,
이어짐/이어지지 않음을 근거와 함께 저장한다. 사건을 합치거나 문서 구성을 바꾸지
않는다. 알아볼 수 없는 답은 아무것도 저장하지 않는다 — 잘못 이은 줄거리가 빠진
줄거리보다 나쁘다.
"""
from __future__ import annotations

import logging
import re
import time
import uuid
from dataclasses import dataclass

from argos.brain import event_relation_store, llm_client
from argos.brain import event_relation_verdict_store as store
from argos.brain._language import language_directive
from argos.brain.event_relation_candidates import eligible_pairs, in_band
from argos.brain.ollama_client import OllamaInfraError
from argos.config import settings
from argos.models.event_relation import RelationVerdict

logger = logging.getLogger(__name__)

PROMPT_VERSION = "1"
"""프롬프트를 바꾸면 올린다 — 저장된 값과 다르면 옛 판정을 다시 묻는다(ARG-343)."""

SUMMARY_CHARS = 600
REASON_CHARS = 500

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

On the first line answer with exactly one word, SEQUEL or UNRELATED. Then give the \
reason in one sentence. Keep the verdict word in English."""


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


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MARKUP = '*`"#'
_PREFIX = re.compile(r'(?:answer|verdict)[\s*`"#]*:[\s*`"#]*', re.IGNORECASE)
# 뒤에 글자가 붙으면 낱말이 아니다 — "SEQUEL이 아니다"를 이어짐으로 읽지 않는다.
_VERDICT = re.compile(r"(SEQUEL|UNRELATED)(?![\w'])", re.IGNORECASE)
_NEGATION = re.compile(r"(?:no|not)(?![a-z])|아니|아님", re.IGNORECASE)
_SEPARATORS = " \t\r\n:-–—.,*`"
_WORDS = {"SEQUEL": RelationVerdict.FOLLOWS, "UNRELATED": RelationVerdict.NOT_FOLLOWS}


def parse_answer(text: str) -> tuple[RelationVerdict, str] | None:
    """``(판정, 근거)``. 조금이라도 모호하면 None(= 아무것도 저장하지 않는다)."""
    body = _THINK_BLOCK.sub("", text or "").strip().lstrip(_MARKUP + " \t\r\n")
    prefix = _PREFIX.match(body)
    if prefix:
        body = body[prefix.end():]
    match = _VERDICT.match(body)
    if match is None:
        return None
    word = match.group(1).upper()
    rest = body[match.end():]
    other = "UNRELATED" if word == "SEQUEL" else "SEQUEL"
    if re.search(rf"(?<![a-z]){other}(?![a-z])", rest, re.IGNORECASE):
        return None
    rest = rest.lstrip(_MARKUP + " \t\r\n")
    if rest.startswith("?"):
        return None
    rest = rest.lstrip(_SEPARATORS)
    if _NEGATION.match(rest):
        return None
    reason = _squash(rest)[:REASON_CHARS]
    if not any(char.isalnum() for char in reason):
        return None
    return _WORDS[word], reason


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
    elapsed_s: float = 0.0
    table_missing: bool = False
    failure: str | None = None


def failure_reason(exc: Exception) -> str:
    """로그·보고에 쓰는 한 줄. SQL 오류의 긴 본문은 첫 줄만 남긴다."""
    if isinstance(exc, OllamaInfraError):
        return "Ollama 연결 실패"
    lines = str(exc).strip().splitlines()
    name = type(exc).__name__
    return f"{name}: {lines[0][:200]}" if lines else name


async def judge_relations(
    session_factory, *, config, client=None, language: str | None = None
) -> RelationJudgeReport:
    """구간 안 후보를 상한까지 묻고 판정마다 커밋한다.

    첫 실패에서 멈춘다(연결이 끊겼으면 남은 쌍도 실패한다). 그때까지 저장한 판정은
    남는다. 세션은 읽기가 끝나면 닫아 모델을 기다리는 동안 트랜잭션을 잡지 않는다.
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
        texts = await store.load_event_texts(session, ids) if ids else {}
        members = await store.load_member_ids(session, ids) if ids else {}

    named = [
        pair
        for pair in pairs
        if pair.earlier.event_id in texts and pair.later.event_id in texts
    ]
    picked = named[: config.relation_judge_max_pairs]

    asked = unreadable = stale = 0
    saved = {RelationVerdict.FOLLOWS: 0, RelationVerdict.NOT_FOLLOWS: 0}
    failure: str | None = None
    attempted = False
    try:
        for pair in picked:
            from_id, to_id = pair.earlier.event_id, pair.later.event_id
            client = client or llm_client.get_llm_client()
            prompt = build_prompt(texts[from_id], texts[to_id], language=language)
            attempted = True
            answer = await client.query(
                "small",
                prompt,
                keep_alive="2m",
                temperature=0.0,
                think=False,
                exclusive=True,  # 짝 확인 모델 등이 남아 있으면 먼저 내린다
                unload_after=False,
            )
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
                    input_sha=store.members_sha(members[from_id], members[to_id]),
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
        unnamed=len(pairs) - len(named),
        stale=stale,
        deferred=len(named) - len(picked),
        elapsed_s=time.monotonic() - started,
        failure=failure,
    )


def format_report(report: RelationJudgeReport) -> list[str]:
    if report.table_missing:
        return [
            "이어진 사건 판정: event_relations 표가 없어 건너뜀 — "
            "alembic upgrade head를 먼저 실행하세요"
        ]
    if report.failure is not None:
        kept = report.follows + report.not_follows
        return [f"이어진 사건 판정: 실패 — {report.failure} (저장 {kept}건은 유지)"]
    lines = [
        f"이어진 사건 판정: 후보 {report.candidates}쌍, 물음 {report.asked}쌍",
        f"  이어짐 {report.follows}건, 이어지지 않음 {report.not_follows}건, "
        f"알아볼 수 없는 답 {report.unreadable}건",
        f"  다음 실행으로 넘김 {report.deferred}쌍, 이름 대기 {report.unnamed}쌍",
        f"  모델 {report.model}, {report.elapsed_s:.0f}초",
    ]
    if report.stale > 0:
        lines.append(f"  그 사이 바뀐 사건 {report.stale}쌍은 저장하지 않음")
    return lines
