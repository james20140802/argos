import math
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from argos.brain.event_backfill import BackfillDoc, plan_backfill
from argos.brain.event_candidates import CandidateNeighbor
from argos.brain.event_scoring import DocumentFeatures
from argos.config import settings

AT = datetime(2026, 9, 1, tzinfo=timezone.utc)


def _doc(embedding, names, at, title="t", summary="s") -> BackfillDoc:
    return BackfillDoc(
        tech_item_id=uuid.uuid4(),
        features=DocumentFeatures(
            embedding=tuple(embedding),
            names=frozenset(names),
            at=at,
            keywords=frozenset(summary.split()),
        ),
        title=title,
        summary=summary,
    )


def _session_without_db_neighbours() -> MagicMock:
    """``db_candidate_source``가 항상 빈 목록을 주는 세션 목.

    ``begin_nested``는 async context manager여야 한다 — 뒤 태스크의 실행·
    재명명 경로가 ``async with session.begin_nested():``를 쓴다.
    """

    @asynccontextmanager
    async def _nested():
        yield None

    session = MagicMock()
    session.begin_nested = MagicMock(side_effect=lambda: _nested())
    # new_event_id가 "이 id의 사건이 이미 있나"를 묻는다 — 없음 = 첫 후보를 쓴다.
    session.scalar = AsyncMock(return_value=None)
    return session


@pytest.mark.asyncio
async def test_two_similar_documents_land_in_one_virtual_event(monkeypatch):
    from argos.brain import event_backfill

    monkeypatch.setattr(
        event_backfill, "db_candidate_source", AsyncMock(return_value=[])
    )
    docs = [
        _doc([1.0, 0.0], ["anthropic"], AT, summary="claude 5 shipped"),
        _doc([1.0, 0.0], ["anthropic"], AT + timedelta(hours=2), summary="claude 5 shipped"),
    ]
    plan = await plan_backfill(
        _session_without_db_neighbours(), docs, config=settings.user.event_detection
    )
    assert plan.new_event_count == 1
    assert len({a.event_id for a in plan.assignments}) == 1
    assert [a.created for a in plan.assignments] == [True, False]


@pytest.mark.asyncio
async def test_unrelated_documents_create_separate_events(monkeypatch):
    from argos.brain import event_backfill

    monkeypatch.setattr(
        event_backfill, "db_candidate_source", AsyncMock(return_value=[])
    )
    docs = [
        _doc([1.0, 0.0], ["anthropic"], AT, summary="claude shipped"),
        _doc([0.0, 1.0], ["mistral"], AT + timedelta(days=13), summary="totally other news"),
    ]
    plan = await plan_backfill(
        _session_without_db_neighbours(), docs, config=settings.user.event_detection
    )
    assert plan.new_event_count == 2
    assert plan.size_distribution == {1: 2}


@pytest.mark.asyncio
async def test_plan_never_writes_to_the_session(monkeypatch):
    from argos.brain import event_backfill

    monkeypatch.setattr(
        event_backfill, "db_candidate_source", AsyncMock(return_value=[])
    )
    session = _session_without_db_neighbours()
    session.add = MagicMock()
    session.add_all = MagicMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.execute = AsyncMock()
    await plan_backfill(
        session,
        [_doc([1.0, 0.0], ["anthropic"], AT)],
        config=settings.user.event_detection,
    )
    session.add.assert_not_called()
    session.add_all.assert_not_called()
    session.flush.assert_not_awaited()
    session.commit.assert_not_awaited()
    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_size_distribution_counts_events_by_document_count(monkeypatch):
    from argos.brain import event_backfill

    monkeypatch.setattr(
        event_backfill, "db_candidate_source", AsyncMock(return_value=[])
    )
    docs = [
        _doc([1.0, 0.0], ["anthropic"], AT, summary="claude shipped"),
        _doc([1.0, 0.0], ["anthropic"], AT + timedelta(hours=1), summary="claude shipped"),
        _doc([0.0, 1.0], ["mistral"], AT + timedelta(days=13), summary="other news here"),
    ]
    plan = await plan_backfill(
        _session_without_db_neighbours(), docs, config=settings.user.event_detection
    )
    assert plan.size_distribution == {2: 1, 1: 1}


@pytest.mark.asyncio
async def test_pending_candidates_are_capped_at_candidate_k_by_cosine(monkeypatch):
    """오버레이 후보가 ``candidate_k``를 넘으면, DB 쿼리(``LIMIT``)와 같은
    규칙(코사인 상위 K)으로 다시 잘라야 한다 — 안 그러면 밀집한 시간 창에서
    미리보기가 실제 실행보다 더 많은 이웃을 보고, 실행이라면 갈랐을 두 문서를
    미리보기가 묶어 버린다. ``candidate_k``는 설정 기본값(25)을 그대로 쓴다
    — 테스트 편의로 낮추면 이 캡이 실제로 25에서 동작하는지 확인할 수 없다.
    """
    from argos.brain import event_backfill

    monkeypatch.setattr(
        event_backfill, "db_candidate_source", AsyncMock(return_value=[])
    )

    calls: list[tuple[DocumentFeatures, list[CandidateNeighbor]]] = []

    def _recording_decide_event(features, candidates, *, event_sizes, config):
        calls.append((features, list(candidates)))
        # 항상 새 사건을 만든다 — 그래야 앞선 문서 하나하나가 뒤 문서의
        # pending 후보로 오버레이에 쌓인다.
        return None

    monkeypatch.setattr(event_backfill, "decide_event", _recording_decide_event)

    config = settings.user.event_detection
    k = config.candidate_k

    # k+5개의 이웃 문서를 서로 다른, 알려진 코사인 유사도로 만든다 — 각도가
    # 0에서 커질수록(인덱스가 커질수록) 주제 문서와의 코사인 유사도가
    # 단조 감소한다.
    neighbour_docs = [
        _doc(
            (math.cos(i * (math.pi / 2) / (k + 5)), math.sin(i * (math.pi / 2) / (k + 5))),
            [],
            AT,
            summary=f"doc {i}",
        )
        for i in range(k + 5)
    ]
    subject = _doc([1.0, 0.0], [], AT, summary="subject")
    docs = [*neighbour_docs, subject]

    await plan_backfill(_session_without_db_neighbours(), docs, config=config)

    subject_features, subject_candidates = calls[-1]
    assert subject_features is subject.features
    assert len(subject_candidates) == k

    # 가장 가까운 k개(각도가 가장 작은, 즉 코사인 유사도가 가장 큰 앞쪽 k개)만
    # 살아남아야 한다.
    expected_ids = {doc.tech_item_id for doc in neighbour_docs[:k]}
    actual_ids = {candidate.tech_item_id for candidate in subject_candidates}
    assert actual_ids == expected_ids


def test_cap_candidates_breaks_cosine_ties_by_id_ascending():
    """코사인 유사도가 완전히 동점이면 ``tech_item_id`` 문자열 오름차순으로
    깬다 — ``_CANDIDATE_SQL``의 ``ORDER BY ..., id``와 같은 규칙이라야 같은
    입력이 두 경로(미리보기·DB 쿼리)에서 항상 같은 결과를 낸다.
    """
    from argos.brain import event_backfill

    subject = DocumentFeatures(
        embedding=(1.0, 0.0), names=frozenset(), at=AT, keywords=frozenset()
    )

    # 세 후보 모두 주제와 동일한 임베딩이라 코사인 유사도가 완전히 동점이다
    # — 유일한 차이는 tech_item_id뿐. 일부러 정렬 안 된 순서로 넣는다.
    ids = sorted([uuid.uuid4() for _ in range(3)], key=str, reverse=True)
    candidates = [
        CandidateNeighbor(
            tech_item_id=tech_item_id,
            features=DocumentFeatures(
                embedding=(1.0, 0.0), names=frozenset(), at=AT, keywords=frozenset()
            ),
            event_ids=(uuid.uuid4(),),
        )
        for tech_item_id in ids
    ]

    capped = event_backfill._cap_candidates(subject, candidates, k=2)

    expected_order = sorted(ids, key=str)[:2]
    assert [candidate.tech_item_id for candidate in capped] == expected_order


@pytest.mark.asyncio
async def test_execute_commits_every_batch(monkeypatch):
    from argos.brain import event_backfill

    monkeypatch.setattr(event_backfill, "db_candidate_source", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        event_backfill,
        "link_document_to_event",
        AsyncMock(side_effect=lambda *a, **kw: event_backfill.LinkResult(uuid.uuid4(), True)),
    )
    session = _session_without_db_neighbours()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    docs = [_doc([1.0, 0.0], ["a"], AT + timedelta(days=i * 40)) for i in range(5)]

    result = await event_backfill.execute_backfill(
        session, docs, config=settings.user.event_detection, batch_size=2
    )

    assert result.assigned == 5
    assert result.created_events == 5
    # 2 + 2 + 1 → 배치 경계 2회 + 마지막 잔여 1회 = 3회
    assert session.commit.await_count == 3


@pytest.mark.asyncio
async def test_execute_commits_exactly_once_per_full_batch(monkeypatch):
    """4건을 batch_size=2로 나누면 2+2 — 잔여가 없으니 마지막 커밋이 중복되지
    않아야 한다. 이 경계 조건을 놓치면 이중 커밋이나 마지막 배치 누락이
    조용히 통과할 수 있다."""
    from argos.brain import event_backfill

    monkeypatch.setattr(event_backfill, "db_candidate_source", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        event_backfill,
        "link_document_to_event",
        AsyncMock(side_effect=lambda *a, **kw: event_backfill.LinkResult(uuid.uuid4(), True)),
    )
    session = _session_without_db_neighbours()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    docs = [_doc([1.0, 0.0], ["a"], AT + timedelta(days=i * 40)) for i in range(4)]

    result = await event_backfill.execute_backfill(
        session, docs, config=settings.user.event_detection, batch_size=2
    )

    assert result.assigned == 4
    # 2 + 2, no trailing partial batch → exactly 2 commits.
    assert session.commit.await_count == 2


@pytest.mark.asyncio
async def test_execute_skips_a_failing_document_without_aborting(monkeypatch):
    from argos.brain import event_backfill

    monkeypatch.setattr(event_backfill, "db_candidate_source", AsyncMock(return_value=[]))
    calls = {"n": 0}

    async def _link(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return event_backfill.LinkResult(uuid.uuid4(), True)

    monkeypatch.setattr(event_backfill, "link_document_to_event", _link)
    session = _session_without_db_neighbours()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    docs = [_doc([1.0, 0.0], ["a"], AT + timedelta(days=i * 40)) for i in range(3)]

    result = await event_backfill.execute_backfill(
        session, docs, config=settings.user.event_detection, batch_size=10
    )

    assert result.assigned == 2
    assert result.skipped == 1


@pytest.mark.asyncio
async def test_execute_flushes_so_the_next_document_sees_the_link(monkeypatch):
    """실행 모드는 오버레이를 쓰지 않는다 — flush한 링크를 DB 조회가 본다."""
    from argos.brain import event_backfill

    monkeypatch.setattr(event_backfill, "db_candidate_source", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        event_backfill,
        "link_document_to_event",
        AsyncMock(side_effect=lambda *a, **kw: event_backfill.LinkResult(uuid.uuid4(), True)),
    )
    session = _session_without_db_neighbours()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    docs = [_doc([1.0, 0.0], ["a"], AT)]

    await event_backfill.execute_backfill(
        session, docs, config=settings.user.event_detection, batch_size=10
    )
    session.flush.assert_awaited()


@pytest.mark.asyncio
async def test_rename_updates_each_event_and_commits_per_batch(monkeypatch):
    from argos.brain import event_backfill
    from argos.brain.event_naming import EvidenceDoc

    applied = AsyncMock(return_value=True)
    monkeypatch.setattr(event_backfill, "apply_event_naming", applied)
    session = _session_without_db_neighbours()
    session.commit = AsyncMock()
    events = [
        event_backfill.StaleEvent(
            event_id=uuid.uuid4(), docs=[EvidenceDoc(title="t", summary="s")]
        )
        for _ in range(3)
    ]

    result = await event_backfill.rename_stale_events(session, events, batch_size=2)

    assert result.renamed == 3
    assert result.skipped == 0
    assert applied.await_count == 3
    assert session.commit.await_count == 2


@pytest.mark.asyncio
async def test_rename_counts_a_failed_generation_as_skipped(monkeypatch):
    from argos.brain import event_backfill
    from argos.brain.event_naming import EvidenceDoc

    monkeypatch.setattr(event_backfill, "apply_event_naming", AsyncMock(return_value=False))
    session = _session_without_db_neighbours()
    session.commit = AsyncMock()
    events = [
        event_backfill.StaleEvent(
            event_id=uuid.uuid4(), docs=[EvidenceDoc(title="t", summary="s")]
        )
    ]

    result = await event_backfill.rename_stale_events(session, events, batch_size=10)

    assert result.renamed == 0
    assert result.skipped == 1


@pytest.mark.asyncio
async def test_rename_collects_a_reason_per_skipped_event(monkeypatch):
    from argos.brain import event_backfill
    from argos.brain.event_naming import EvidenceDoc

    events = [
        event_backfill.StaleEvent(
            event_id=uuid.uuid4(), docs=[EvidenceDoc(title="t")], title=title
        )
        for title in ("성공", "빠짐", "터짐", None)
    ]

    async def _apply(session, event_id, docs, *, failure_out=None, **kwargs):
        if event_id == events[0].event_id:
            return True
        if event_id == events[1].event_id:
            failure_out.append("빠진 이름: HN")
            return False
        if event_id == events[2].event_id:
            raise ValueError("boom")
        return False

    monkeypatch.setattr(event_backfill, "apply_event_naming", _apply)
    session = _session_without_db_neighbours()
    session.commit = AsyncMock()

    result = await event_backfill.rename_stale_events(session, events)

    assert result.renamed == 1
    assert result.skipped == len(result.failures) == 3
    assert [(f.event_id, f.title, f.reason) for f in result.failures] == [
        (events[1].event_id, "빠짐", "빠진 이름: HN"),
        (events[2].event_id, "터짐", "처리 오류 (ValueError)"),
        (events[3].event_id, None, "알 수 없는 이유"),
    ]


@pytest.mark.asyncio
async def test_rename_forwards_the_snapshot_version_as_the_write_guard(monkeypatch):
    """스냅샷 시점의 행 버전이 apply_event_naming까지 그대로 간다 (ARG-274)."""
    from argos.brain import event_backfill
    from argos.brain.event_naming import EvidenceDoc

    applied = AsyncMock(return_value=True)
    monkeypatch.setattr(event_backfill, "apply_event_naming", applied)
    session = _session_without_db_neighbours()
    session.commit = AsyncMock()
    snapshot = datetime(2026, 9, 2, 4, 0, tzinfo=timezone.utc)

    await event_backfill.rename_stale_events(
        session,
        [
            event_backfill.StaleEvent(
                event_id=uuid.uuid4(),
                docs=[EvidenceDoc(title="t", summary="s")],
                updated_at=snapshot,
            )
        ],
        batch_size=10,
    )

    assert applied.await_args.kwargs["expected_updated_at"] == snapshot


def test_stale_event_query_reads_the_row_version_for_the_guard():
    """근거와 같은 SELECT에서 updated_at을 들고 나와야 가드를 걸 수 있다."""
    from argos.brain.event_backfill import _STALE_EVENTS_SQL

    assert "updated_at" in str(_STALE_EVENTS_SQL).lower()


@pytest.mark.parametrize("sql_name", ["_STALE_EVENTS_SQL", "_RESUMMARIZE_EVENTS_SQL"])
def test_stale_event_query_reads_bodies_sources_and_names_not_item_summaries(sql_name):
    """ARG-308: 근거는 본문 전부다 — 기사별 요약·digest는 읽지 않는다."""
    from argos.brain import event_backfill

    compiled = " ".join(str(getattr(event_backfill, sql_name)).split()).lower()
    assert "i.summary" not in compiled
    assert "digest" not in compiled
    assert "left(i.raw_content, :doc_max_chars) as doc_body" in compiled
    assert "i.source_url as doc_source" in compiled
    assert "as doc_names" in compiled and "document_entities" in compiled


def test_resummarize_query_also_targets_events_without_sections():
    from argos.brain.event_backfill import _RESUMMARIZE_EVENTS_SQL, _STALE_EVENTS_SQL

    assert "sections is null" in str(_RESUMMARIZE_EVENTS_SQL).lower()
    assert "sections is null" not in str(_STALE_EVENTS_SQL).lower()
    assert "merged_into_id is null" in str(_RESUMMARIZE_EVENTS_SQL).lower()


@pytest.mark.asyncio
async def test_fetch_stale_events_builds_docs_with_source_and_names():
    from argos.brain import event_backfill

    event_id = uuid.uuid4()
    row = MagicMock(
        event_id=event_id,
        event_updated_at=None,
        doc_title="Anthropic launches Claude Duet",
        doc_source="https://anthropic.com/news/duet",
        doc_body="body",
        doc_names=["Anthropic", "Claude Duet"],
    )
    result = MagicMock()
    result.all = MagicMock(return_value=[row])
    session = MagicMock()
    session.execute = AsyncMock(return_value=result)

    events = await event_backfill.fetch_stale_events(session, include_unsectioned=True)

    assert session.execute.await_args.args[0] is event_backfill._RESUMMARIZE_EVENTS_SQL
    (doc,) = events[0].docs
    assert doc.source == "https://anthropic.com/news/duet"
    assert doc.names == ("Anthropic", "Claude Duet")
    assert doc.summary is None


def test_stale_event_defaults_to_no_guard():
    """스냅샷 없이 만든 StaleEvent는 가드를 걸지 않는다 (온라인 경로와 같은 계약)."""
    from argos.brain.event_backfill import StaleEvent

    assert StaleEvent(event_id=uuid.uuid4(), docs=[]).updated_at is None


def test_stale_event_query_orders_evidence_newest_link_first():
    """근거 정렬이 곧 프롬프트 표본이다 — 최근 링크가 앞에 와야 한다 (ARG-274).

    DB 없는 CI에서도 도는 문자열 수준 회귀. 실제 순서는
    ``tests/brain/test_stale_evidence_order_db.py``가 Postgres로 확인한다.
    """
    from argos.brain.event_backfill import _STALE_EVENTS_SQL

    order_by = str(_STALE_EVENTS_SQL).lower().rsplit("order by", 1)[1]
    assert "ed.created_at desc" in order_by
    assert "i.published_at desc" in order_by


def test_stale_event_query_excludes_tombstones_and_targets_stale_or_untitled():
    """SQL 문자열 수준 회귀 — 조건 세 개가 모두 남아 있어야 한다."""
    from argos.brain.event_backfill import _STALE_EVENTS_SQL

    sql = str(_STALE_EVENTS_SQL).lower()
    assert "naming_stale" in sql
    assert "title is null" in sql
    assert "merged_into_id is null" in sql


@pytest.mark.asyncio
async def test_weak_neighbours_do_not_snowball_into_one_event(monkeypatch):
    """ARG-282: 약한 이웃이 여럿 모여도 사건이 불어나지 않는다.

    첫 두 문서는 똑같아 한 사건이 된다. 뒤의 문서들은 모두와 코사인 0.5
    (쌍 점수 ≈ 0.43 — 실제 코퍼스의 이웃 점수 중앙값과 같다)라 누구와도 같은
    사건이 아니다. 예전 낮 규칙은 그 사건의 두 이웃 표를 더해(0.86) 붙였고,
    그러면 다음 문서는 더 많은 표를 받아 또 붙었다 — 실제 코퍼스에서 1,669건 중
    1,603건을 사건 하나로 만든 눈덩이다.
    """
    from argos.brain import event_backfill

    monkeypatch.setattr(
        event_backfill, "db_candidate_source", AsyncMock(return_value=[])
    )
    dims = 12
    common = [1.0] + [0.0] * (dims - 1)

    def _half_shared(index: int) -> list[float]:
        # 공통 축 √½ + 자기 축 √½ → 서로 다른 둘의 코사인은 정확히 0.5.
        vector = [value * math.sqrt(0.5) for value in common]
        vector[index] += math.sqrt(0.5)
        return vector

    docs = [
        _doc(_half_shared(1), [], AT, summary="seed"),
        _doc(_half_shared(1), [], AT + timedelta(minutes=5), summary="seed"),
    ] + [
        _doc(_half_shared(index), [], AT + timedelta(hours=index), summary=f"other {index}")
        for index in range(2, dims)
    ]
    plan = await plan_backfill(
        _session_without_db_neighbours(), docs, config=settings.user.event_detection
    )

    assert plan.size_distribution == {2: 1, 1: dims - 2}


@pytest.mark.asyncio
async def test_preview_counts_pending_documents_as_event_size(monkeypatch):
    """미리보기의 사건 크기는 오버레이에 쌓인 창 안 문서 수다.

    실행 모드는 링크를 flush해 DB가 세므로, 미리보기도 같은 수를 넘겨야 두
    모드의 판정이 같다. 창 밖 문서는 세지 않는다 — 밤의 재군집도 기간 밖
    문서는 보지 않는다.
    """
    from argos.brain import event_backfill

    monkeypatch.setattr(
        event_backfill, "db_candidate_source", AsyncMock(return_value=[])
    )
    window = settings.user.event_detection.window_days
    seen_sizes: list[dict] = []
    real_decide = event_backfill.decide_event

    def _recording(features, candidates, *, event_sizes, config):
        seen_sizes.append(dict(event_sizes))
        return real_decide(features, candidates, event_sizes=event_sizes, config=config)

    monkeypatch.setattr(event_backfill, "decide_event", _recording)

    docs = [
        _doc([1.0, 0.0], ["anthropic"], AT - timedelta(days=window + 1), summary="claude"),
        _doc([1.0, 0.0], ["anthropic"], AT, summary="claude"),
        _doc([1.0, 0.0], ["anthropic"], AT + timedelta(hours=1), summary="claude"),
        _doc([1.0, 0.0], ["anthropic"], AT + timedelta(hours=2), summary="claude"),
    ]
    plan = await plan_backfill(
        _session_without_db_neighbours(), docs, config=settings.user.event_detection
    )

    # 첫 문서는 창 밖이라 둘째와 따로 간다. 둘째·셋째가 한 사건이 된 뒤,
    # 넷째가 보는 그 사건의 크기는 2다 (창 밖 첫 문서의 사건은 빠진다).
    joined = plan.assignments[1].event_id
    assert plan.assignments[2].event_id == joined
    assert seen_sizes[3] == {joined: 2}


@pytest.mark.asyncio
async def test_preview_virtual_event_ids_are_deterministic(monkeypatch):
    # 이득이 같으면 choose_event가 사건 id 순서로 고른다 — 가상 id가 무작위면
    # 같은 입력의 미리보기가 돌릴 때마다 다른 분할을 낸다.
    from argos.brain import event_backfill

    monkeypatch.setattr(
        event_backfill, "db_candidate_source", AsyncMock(return_value=[])
    )
    docs = [
        _doc([1.0, 0.0], ["anthropic"], AT, summary="claude 5 shipped"),
        _doc([0.0, 1.0], ["openai"], AT + timedelta(hours=1), summary="gpt 7 shipped"),
    ]
    config = settings.user.event_detection
    first = await plan_backfill(_session_without_db_neighbours(), docs, config=config)
    second = await plan_backfill(_session_without_db_neighbours(), docs, config=config)
    assert [a.event_id for a in first.assignments] == [
        a.event_id for a in second.assignments
    ]


@pytest.mark.asyncio
async def test_fetch_stale_events_carries_the_body_and_passes_the_cap():
    """ARG-310: 본문이 EvidenceDoc.body로 실리고, SQL에 본문 상한이 바인딩된다."""
    from types import SimpleNamespace

    from argos.brain import event_backfill

    event_id = uuid.uuid4()
    rows = [
        SimpleNamespace(
            event_id=event_id, event_updated_at=AT, doc_title="t1", doc_source="https://a.com/1",
            doc_body="body one", doc_names=["A1"],
        ),
        SimpleNamespace(
            event_id=event_id, event_updated_at=AT, doc_title="t2", doc_source=None,
            doc_body=None, doc_names=None,
        ),
    ]
    result = MagicMock()
    result.all.return_value = rows
    session = MagicMock()
    session.execute = AsyncMock(return_value=result)

    events = await event_backfill.fetch_stale_events(session)

    assert [d.body for d in events[0].docs] == ["body one", None]
    params = session.execute.await_args.args[1]
    assert params["doc_max_chars"] == settings.user.event_summary.doc_max_chars
    assert "doc_max_chars" in str(session.execute.await_args.args[0])


@pytest.mark.asyncio
async def test_rename_result_records_elapsed_seconds(monkeypatch):
    from argos.brain import event_backfill
    from argos.brain.event_naming import EvidenceDoc

    monkeypatch.setattr(event_backfill, "apply_event_naming", AsyncMock(return_value=True))
    session = _session_without_db_neighbours()
    session.commit = AsyncMock()
    events = [
        event_backfill.StaleEvent(
            event_id=uuid.uuid4(), docs=[EvidenceDoc(title="t", summary="s")]
        )
    ]
    result = await event_backfill.rename_stale_events(session, events)
    assert result.elapsed_seconds >= 0.0


_NS = uuid.UUID("6f1c5b0e-2d4a-4e8b-9c3f-a1d2e3f4b5c6")


@pytest.mark.asyncio
async def test_new_event_id_is_uuid5_of_the_opening_document():
    from argos.brain.event_backfill import new_event_id

    item = uuid.uuid4()
    session = _session_without_db_neighbours()
    assert await new_event_id(session, item) == uuid.uuid5(_NS, str(item))


@pytest.mark.asyncio
async def test_new_event_id_skips_ids_that_already_exist():
    from argos.brain.event_backfill import new_event_id

    item = uuid.uuid4()
    session = _session_without_db_neighbours()
    session.scalar = AsyncMock(side_effect=[1, 1, None])
    assert await new_event_id(session, item) == uuid.uuid5(_NS, f"{item}#2")
    assert session.scalar.await_count == 3


@pytest.mark.asyncio
async def test_execute_passes_the_same_new_event_id_the_preview_uses(monkeypatch):
    from argos.brain import event_backfill

    monkeypatch.setattr(
        event_backfill, "db_candidate_source", AsyncMock(return_value=[])
    )
    link = AsyncMock(
        side_effect=lambda *a, **kw: event_backfill.LinkResult(
            kw["new_event_id"], True
        )
    )
    monkeypatch.setattr(event_backfill, "link_document_to_event", link)
    docs = [_doc([1.0, 0.0], ["a"], AT + timedelta(days=i * 40)) for i in range(3)]
    config = settings.user.event_detection

    plan = await plan_backfill(_session_without_db_neighbours(), docs, config=config)
    session = _session_without_db_neighbours()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    await event_backfill.execute_backfill(session, docs, config=config)

    passed = [call.kwargs["new_event_id"] for call in link.await_args_list]
    assert passed == [a.event_id for a in plan.assignments]


@pytest.mark.asyncio
async def test_preview_and_execute_break_a_tie_the_same_way(monkeypatch):
    """AC1: 이득이 정확히 같은 두 사건 사이에서 미리보기와 실행이 같은 쪽을 고른다.

    기존 사건 X(문서 A)와, 이번 실행에서 B가 여는 새 사건이 C에게 똑같은
    이득을 준다. 동점은 사건 id 문자열 순서로 갈리는데, 실행이 새 사건에
    ``uuid4``를 쓰면 미리보기(uuid5)와 다른 id라 다른 쪽이 이길 수 있다.
    """
    from argos.brain import event_assignment, event_backfill
    from argos.brain.event_scoring import NeighborEdge, choose_event

    monkeypatch.setattr(event_assignment, "edge_weight", lambda *a, **kw: 0.9)
    config = settings.user.event_detection

    doc_a = _doc([1.0, 0.0], ["x"], AT)
    doc_b = _doc([1.0, 0.0], ["x"], AT + timedelta(days=100))
    doc_c = _doc([1.0, 0.0], ["x"], AT + timedelta(days=101))
    b_event = uuid.uuid5(_NS, str(doc_b.tech_item_id))
    # B의 새 사건 id보다 문자열상 딱 한 칸 큰 X — uuid5 규칙이면 B의 사건이 이긴다.
    x_event = uuid.UUID(int=b_event.int + 1)
    assert str(x_event) > str(b_event)

    # 동점이 실제로 choose_event를 통과한다는 확인.
    tie = choose_event(
        [NeighborEdge((x_event,), 0.9), NeighborEdge((b_event,), 0.9)],
        event_sizes={x_event: 1, b_event: 1},
        join_threshold=config.join_threshold,
        resolution=config.assignment_resolution,
    )
    assert tie == b_event

    neighbour_of = {
        doc_b.tech_item_id: [],  # B는 시간 창 밖이라 A가 후보가 아니다
        doc_c.tech_item_id: [doc_a.tech_item_id, doc_b.tech_item_id],
    }
    docs_by_id = {d.tech_item_id: d for d in (doc_a, doc_b, doc_c)}

    async def _run(mode: str) -> dict[uuid.UUID, uuid.UUID]:
        linked: dict[uuid.UUID, uuid.UUID] = {doc_a.tech_item_id: x_event}

        async def _source(session, *, embedding, at, config, exclude_id):
            return [
                CandidateNeighbor(
                    tech_item_id=i,
                    features=docs_by_id[i].features,
                    event_ids=(linked[i],),
                )
                for i in neighbour_of[exclude_id]
                if mode == "preview" and i == doc_a.tech_item_id
                or mode == "execute" and i in linked
            ]

        async def _sizes(session, *, candidates, at, config, exclude_id):
            sizes: dict[uuid.UUID, int] = {}
            for i, e in linked.items():
                if i != exclude_id and any(e in c.event_ids for c in candidates):
                    sizes[e] = sizes.get(e, 0) + 1
            return sizes

        async def _link(session, *, tech_item_id, event_id, occurred_at, new_event_id=None):
            created = event_id is None
            event_id = event_id or new_event_id or uuid.uuid4()
            linked[tech_item_id] = event_id
            return event_backfill.LinkResult(event_id, created)

        monkeypatch.setattr(event_backfill, "db_candidate_source", _source)
        monkeypatch.setattr(event_backfill, "db_event_sizes", _sizes)
        monkeypatch.setattr(event_backfill, "link_document_to_event", _link)
        session = _session_without_db_neighbours()
        session.commit = AsyncMock()
        session.flush = AsyncMock()
        if mode == "preview":
            plan = await plan_backfill(session, [doc_b, doc_c], config=config)
            return {a.doc.tech_item_id: a.event_id for a in plan.assignments}
        await event_backfill.execute_backfill(session, [doc_b, doc_c], config=config)
        return {i: e for i, e in linked.items() if i != doc_a.tech_item_id}

    preview = await _run("preview")
    execute = await _run("execute")

    assert preview[doc_c.tech_item_id] == b_event
    assert preview == execute
