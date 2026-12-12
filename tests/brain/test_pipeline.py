"""Tests for argos.brain.pipeline (ARG-39, ARG-54, ARG-87).

Single-URL run_brain_pipeline and batch run_batch_brain_pipeline: triage →
embed → assign event → save. ARG-323: the article-to-article genealogy stage
is gone, so no large-model call can happen in either path.
We mock every node so the tests run without Docker or Ollama.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from argos.brain import pipeline as brain_pipeline
from argos.brain.entity_extraction import ExtractedName
from argos.brain.near_duplicate import simhash as compute_simhash
from argos.brain.titles import derive_title
from argos.models.tech_item import CategoryType


@pytest.fixture(autouse=True)
def event_summary_unloads(monkeypatch):
    """ARG-310: never let a test reach a real Ollama through the summary-model unload."""
    unloads: list[str] = []

    class _Client:
        async def unload(self, role):
            unloads.append(role)

    monkeypatch.setattr(brain_pipeline, "get_event_summary_llm_client", lambda: _Client())
    return unloads


def _triaged_state(**overrides):
    base = {
        "raw_text": "x",
        "source_url": "https://example.com",
        "is_valid": True,
        "trust_score": 0.7,
        "summary": "s",
        "extracted_info": None,
        "related_tech_ids": [],
        "succession_result": None,
        "saved": False,
        "genealogy_skipped": False,
        "genealogy_skip_reason": None,
        "source_category": None,
        "category": None,
    }
    base.update(overrides)
    return base


@pytest.mark.asyncio
async def test_run_brain_pipeline_returns_early_when_triage_fails(monkeypatch):
    rejected = _triaged_state(is_valid=False)
    monkeypatch.setattr(
        brain_pipeline, "triage_node", AsyncMock(return_value=rejected)
    )
    embed_mock = AsyncMock()
    monkeypatch.setattr(brain_pipeline, "embed_and_search_node", embed_mock)
    save_mock = AsyncMock()
    monkeypatch.setattr(brain_pipeline, "save_node", save_mock)

    result = await brain_pipeline.run_brain_pipeline("x", "https://e.com", MagicMock())

    assert result["is_valid"] is False
    embed_mock.assert_not_awaited()
    save_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_brain_pipeline_goes_from_triage_straight_to_embed(monkeypatch):
    """ARG-308: 기사별 digest를 더 만들지 않는다 — triage 다음이 바로 embed다."""
    import argos.brain.pipeline as pipe

    calls = []

    async def fake_triage(state):
        calls.append("triage")
        return {**state, "is_valid": True, "trust_score": 0.9, "category": None}

    async def fake_embed(state, session):
        calls.append("embed")
        return {**state, "genealogy_skipped": True}

    saved = {}

    async def fake_save(state, session, **kw):
        saved.update(state)
        return {**state, "saved": True}

    monkeypatch.setattr(pipe, "triage_node", fake_triage)
    monkeypatch.setattr(pipe, "embed_and_search_node", fake_embed)
    monkeypatch.setattr(pipe, "save_node", fake_save)

    await pipe.run_brain_pipeline("raw", "https://e.com", session=object())

    assert calls == ["triage", "embed"]
    assert not hasattr(pipe, "digest_node")
    assert saved.get("digest") is None


# ---------------------------------------------------------------------------
# run_brain_pipeline — source_category forwarding (ARG-54)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_brain_pipeline_forwards_source_category_into_initial_state(
    monkeypatch,
):
    """source_category kwarg must be seeded into the initial BrainState."""
    triaged = _triaged_state(source_category=CategoryType.MAINSTREAM)
    cold = _triaged_state(
        genealogy_skipped=True,
        genealogy_skip_reason="cold_start",
        source_category=CategoryType.MAINSTREAM,
    )
    saved = {**cold, "saved": True}

    captured_initial: dict = {}

    async def _fake_triage(state):
        captured_initial.update(state)
        return triaged

    monkeypatch.setattr(brain_pipeline, "triage_node", _fake_triage)
    monkeypatch.setattr(
        brain_pipeline, "embed_and_search_node", AsyncMock(return_value=cold)
    )
    monkeypatch.setattr(
        brain_pipeline, "save_node", AsyncMock(return_value=saved)
    )

    await brain_pipeline.run_brain_pipeline(
        "x", "https://e.com", MagicMock(), source_category=CategoryType.MAINSTREAM
    )

    assert captured_initial["source_category"] is CategoryType.MAINSTREAM
    assert captured_initial["category"] is None


@pytest.mark.asyncio
async def test_run_brain_pipeline_defaults_source_category_to_none(monkeypatch):
    """When called without source_category, initial state must have None for both fields."""
    captured_initial: dict = {}

    rejected = _triaged_state(is_valid=False)

    async def _fake_triage(state):
        captured_initial.update(state)
        return rejected

    monkeypatch.setattr(brain_pipeline, "triage_node", _fake_triage)
    monkeypatch.setattr(brain_pipeline, "embed_and_search_node", AsyncMock())
    monkeypatch.setattr(brain_pipeline, "save_node", AsyncMock())

    await brain_pipeline.run_brain_pipeline("x", "https://e.com", MagicMock())

    assert captured_initial["source_category"] is None
    assert captured_initial["category"] is None


# ---------------------------------------------------------------------------
# run_batch_brain_pipeline (ARG-87)
# ---------------------------------------------------------------------------


def _item(url: str = "https://example.com", content: str = "tech content") -> dict:
    return {"source_url": url, "raw_content": content, "_source": "test"}


def _batch_state(**overrides) -> dict:
    base = {
        "raw_text": "x",
        "source_url": "https://example.com",
        "is_valid": True,
        "trust_score": 0.7,
        "summary": "s",
        "extracted_info": None,
        "related_tech_ids": [],
        "succession_result": None,
        "saved": False,
        "genealogy_skipped": False,
        "genealogy_skip_reason": None,
        "source_category": None,
        "category": None,
    }
    base.update(overrides)
    return base


@pytest.mark.asyncio
async def test_batch_pipeline_empty_items():
    session = MagicMock()
    result = await brain_pipeline.run_batch_brain_pipeline([], session)
    assert result == []


@pytest.mark.asyncio
async def test_batch_pipeline_infra_error_row_not_marked_saved(monkeypatch):
    """An Ollama-infra-error row (triage_error set, is_valid=False) must skip
    the save path: save_node is never called and saved stays falsy, so the run
    summary does not count it as a phantom insert. (ARG-190)"""
    infra = _batch_state(is_valid=False, triage_error="ollama down", trust_score=None)

    monkeypatch.setattr(
        brain_pipeline, "batch_triage_states", AsyncMock(return_value=[infra])
    )
    monkeypatch.setattr(
        brain_pipeline,
        "batch_embed_and_search_node",
        AsyncMock(return_value=[infra]),
    )
    save_spy = AsyncMock()
    monkeypatch.setattr(brain_pipeline, "save_node", save_spy)

    session = MagicMock()
    session.begin_nested = MagicMock(return_value=AsyncMock(
        __aenter__=AsyncMock(return_value=None),
        __aexit__=AsyncMock(return_value=False),
    ))
    session.flush = AsyncMock()

    results = await brain_pipeline.run_batch_brain_pipeline([_item()], session)

    assert len(results) == 1
    assert not results[0].get("saved")  # not counted as saved_new
    assert results[0]["triage_error"] == "ollama down"  # still retained by Stage 6
    save_spy.assert_not_awaited()


# ---------------------------------------------------------------------------
# run_batch_brain_pipeline — batch flush (ARG-90)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_batch_pipeline_flushes_once_per_item_inside_savepoint(monkeypatch):
    """Batch pipeline must call session.flush() once per item (inside each savepoint),
    so constraint violations are isolated per-item rather than aborting the whole batch."""
    n = 3
    items = [_item(f"https://example.com/{i}") for i in range(n)]
    states = [
        _batch_state(
            source_url=f"https://example.com/{i}",
            genealogy_skipped=True,
            genealogy_skip_reason="cold_start",
        )
        for i in range(n)
    ]
    saved_states = [{**s, "saved": True} for s in states]

    monkeypatch.setattr(
        brain_pipeline, "batch_triage_states", AsyncMock(return_value=states)
    )
    monkeypatch.setattr(
        brain_pipeline,
        "batch_embed_and_search_node",
        AsyncMock(return_value=states),
    )
    monkeypatch.setattr(
        brain_pipeline, "save_node", AsyncMock(side_effect=saved_states)
    )

    session = MagicMock()
    session.begin_nested = MagicMock(return_value=AsyncMock(
        __aenter__=AsyncMock(return_value=None),
        __aexit__=AsyncMock(return_value=False),
    ))
    session.flush = AsyncMock()

    results = await brain_pipeline.run_batch_brain_pipeline(items, session)

    assert len(results) == n
    # Each item gets its own flush inside its savepoint — N flushes total.
    assert session.flush.await_count == n


@pytest.mark.asyncio
async def test_batch_pipeline_save_node_called_with_flush_false(monkeypatch):
    """Each save_node call in the batch pipeline must pass flush=False."""
    items = [_item(f"https://example.com/{i}") for i in range(2)]
    states = [
        _batch_state(
            source_url=f"https://example.com/{i}",
            genealogy_skipped=True,
            genealogy_skip_reason="cold_start",
        )
        for i in range(2)
    ]

    monkeypatch.setattr(
        brain_pipeline, "batch_triage_states", AsyncMock(return_value=states)
    )
    monkeypatch.setattr(
        brain_pipeline,
        "batch_embed_and_search_node",
        AsyncMock(return_value=states),
    )

    captured_kwargs: list[dict] = []

    async def _capturing_save(state, *, session, flush=True):
        captured_kwargs.append({"flush": flush})
        return {**state, "saved": True}

    monkeypatch.setattr(brain_pipeline, "save_node", _capturing_save)

    session = MagicMock()
    session.begin_nested = MagicMock(return_value=AsyncMock(
        __aenter__=AsyncMock(return_value=None),
        __aexit__=AsyncMock(return_value=False),
    ))
    session.flush = AsyncMock()

    await brain_pipeline.run_batch_brain_pipeline(items, session)

    # All save_node calls must have flush=False.
    assert len(captured_kwargs) == 2
    assert all(kw["flush"] is False for kw in captured_kwargs)


# ---------------------------------------------------------------------------
# Tests: published_at threading through _make_initial_state
# ---------------------------------------------------------------------------

def test_make_initial_state_includes_published_at():
    """_make_initial_state must forward _published_at from item dict."""
    from datetime import datetime, timezone

    pub = datetime(2024, 5, 1, 10, 0, 0, tzinfo=timezone.utc)
    item = {
        "source_url": "https://example.com",
        "raw_content": "content",
        "_source_category": None,
        "_published_at": pub,
    }
    state = brain_pipeline._make_initial_state(item)
    assert state.get("published_at") == pub


def test_make_initial_state_published_at_none_when_missing():
    """_make_initial_state must set published_at=None when _published_at absent."""
    item = {
        "source_url": "https://example.com",
        "raw_content": "content",
        "_source_category": None,
    }
    state = brain_pipeline._make_initial_state(item)
    assert state.get("published_at") is None


@pytest.mark.asyncio
async def test_run_brain_pipeline_forwards_published_at_into_initial_state(
    monkeypatch,
):
    """published_at kwarg must be seeded into the initial BrainState."""
    from datetime import datetime, timezone

    pub = datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc)
    captured_initial: dict = {}
    rejected = _triaged_state(is_valid=False)

    async def _fake_triage(state):
        captured_initial.update(state)
        return rejected

    monkeypatch.setattr(brain_pipeline, "triage_node", _fake_triage)
    monkeypatch.setattr(brain_pipeline, "embed_and_search_node", AsyncMock())
    monkeypatch.setattr(brain_pipeline, "save_node", AsyncMock())

    await brain_pipeline.run_brain_pipeline(
        "x", "https://e.com", MagicMock(), published_at=pub
    )

    assert captured_initial["published_at"] == pub


@pytest.mark.asyncio
async def test_run_brain_pipeline_published_at_defaults_to_none(monkeypatch):
    """When called without published_at, initial state must have None."""
    captured_initial: dict = {}
    rejected = _triaged_state(is_valid=False)

    async def _fake_triage(state):
        captured_initial.update(state)
        return rejected

    monkeypatch.setattr(brain_pipeline, "triage_node", _fake_triage)
    monkeypatch.setattr(brain_pipeline, "embed_and_search_node", AsyncMock())
    monkeypatch.setattr(brain_pipeline, "save_node", AsyncMock())

    await brain_pipeline.run_brain_pipeline("x", "https://e.com", MagicMock())

    assert captured_initial["published_at"] is None


# ---------------------------------------------------------------------------
# name extraction wiring (ARG-263) — guards the actual pipeline call sites,
# not just the _attach_extracted_names helper in isolation. If the wiring
# call at either site is deleted, or moved past a future assignment stage,
# these must fail.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_brain_pipeline_attaches_extracted_names_before_save(monkeypatch):
    """단일 경로: embed 뒤·save 앞에서 이름이 실제로 state에 실려야 한다."""
    triaged = _triaged_state()
    cold = _triaged_state(genealogy_skipped=True, genealogy_skip_reason="cold_start")

    monkeypatch.setattr(brain_pipeline, "triage_node", AsyncMock(return_value=triaged))
    monkeypatch.setattr(
        brain_pipeline, "embed_and_search_node", AsyncMock(return_value=cold)
    )

    extracted = [[ExtractedName(canonical="anthropic", surface="Anthropic")]]
    extract_mock = MagicMock(return_value=extracted)
    monkeypatch.setattr(brain_pipeline, "extract_names", extract_mock)

    async def _fake_save(state, *, session, flush=True):
        return {**state, "saved": True}

    monkeypatch.setattr(brain_pipeline, "save_node", _fake_save)

    session = MagicMock()
    result = await brain_pipeline.run_brain_pipeline("x", "https://e.com", session)

    extract_mock.assert_called_once_with(
        [cold["raw_text"]], titles=[derive_title(cold["raw_text"])]
    )
    assert result["entity_names"] == ["anthropic"]
    assert result["entity_names_extracted"] == [
        ExtractedName(canonical="anthropic", surface="Anthropic")
    ]


@pytest.mark.asyncio
async def test_run_brain_pipeline_computes_simhash_before_save(monkeypatch):
    """단일 경로: 이름 추출과 같은 자리에서 SimHash도 state에 실려야 한다.

    ARG-267: 근거 수 집계(event_evidence.evidence_count)가 저장된 SimHash에
    기대므로, 이 배선이 사라지면 save_node가 항상 simhash=None으로 저장하게
    되고 재배포본도 접히지 않는다.
    """
    triaged = _triaged_state()
    cold = _triaged_state(genealogy_skipped=True, genealogy_skip_reason="cold_start")

    monkeypatch.setattr(brain_pipeline, "triage_node", AsyncMock(return_value=triaged))
    monkeypatch.setattr(
        brain_pipeline, "embed_and_search_node", AsyncMock(return_value=cold)
    )
    monkeypatch.setattr(brain_pipeline, "extract_names", MagicMock(return_value=[[]]))

    async def _fake_save(state, *, session, flush=True):
        return {**state, "saved": True}

    monkeypatch.setattr(brain_pipeline, "save_node", _fake_save)

    session = MagicMock()
    result = await brain_pipeline.run_brain_pipeline("x", "https://e.com", session)

    assert result["simhash"] == compute_simhash(cold["raw_text"])


@pytest.mark.asyncio
async def test_batch_pipeline_attaches_extracted_names_to_valid_states_only(
    monkeypatch,
):
    """배치 경로: Stage 2 뒤에서 유효한 state에만 이름이 실린다.

    유효하지 않은 state는 애초에 이름을 매달 문서로 저장되지 않으므로
    건드리지 않아야 한다 — 이 구분이 무너지면 배정 단계가 존재하지 않는
    문서에도 이름 항을 계산하려 들게 된다.
    """
    valid = _batch_state(
        source_url="https://example.com/valid",
        genealogy_skipped=True,
        genealogy_skip_reason="cold_start",
    )
    invalid = _batch_state(
        is_valid=False, raw_text="junk", source_url="https://example.com/invalid"
    )

    monkeypatch.setattr(
        brain_pipeline, "batch_triage_states", AsyncMock(return_value=[valid, invalid])
    )
    monkeypatch.setattr(
        brain_pipeline,
        "batch_embed_and_search_node",
        AsyncMock(return_value=[valid, invalid]),
    )

    extracted = [[ExtractedName(canonical="anthropic", surface="Anthropic")]]
    extract_mock = MagicMock(return_value=extracted)
    monkeypatch.setattr(brain_pipeline, "extract_names", extract_mock)

    async def _fake_save(state, *, session, flush=True):
        return {**state, "saved": True}

    monkeypatch.setattr(brain_pipeline, "save_node", _fake_save)

    session = MagicMock()
    session.begin_nested = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=None),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    session.flush = AsyncMock()

    results = await brain_pipeline.run_batch_brain_pipeline(
        [
            _item(url="https://example.com/valid"),
            _item(url="https://example.com/invalid"),
        ],
        session,
    )

    # 배치 계약: 유효한 문서(1개)만 한 번의 호출로 넘긴다 — invalid의 raw_text
    # ("junk")는 여기 나타나면 안 된다.
    extract_mock.assert_called_once_with(
        [valid["raw_text"]], titles=[derive_title(valid["raw_text"])]
    )

    # ARG-266: Stage 4 now sorts by (published_at, source_url) before saving,
    # so results are no longer in input order — look each one up by URL.
    by_url = {r["source_url"]: r for r in results}
    valid_result = by_url["https://example.com/valid"]
    invalid_result = by_url["https://example.com/invalid"]

    assert valid_result["entity_names"] == ["anthropic"]
    assert valid_result["entity_names_extracted"] == [
        ExtractedName(canonical="anthropic", surface="Anthropic")
    ]
    assert "entity_names" not in invalid_result
    assert "entity_names_extracted" not in invalid_result
    # ARG-267: SimHash도 같은 자리에서 계산되므로 같은 유효성 구분을 따른다.
    assert valid_result["simhash"] == compute_simhash(valid["raw_text"])
    assert "simhash" not in invalid_result


# ---------------------------------------------------------------------------
# ARG-266: assign_event_node wiring in front of every save_node call site
# ---------------------------------------------------------------------------
#
# run_brain_pipeline and run_batch_brain_pipeline both go through the
# module-private _assign_then_save helper. These tests prove
# assign_event_node runs immediately before save_node at each site, and that save_node receives the event_id it
# produced — not that assign_event_node itself makes correct decisions
# (that's tests/brain/test_assign_event.py's job).


@pytest.mark.asyncio
async def test_run_brain_pipeline_cold_start_assigns_before_saving(monkeypatch):
    """Genealogy-skipped (cold start) path: assign runs, then save sees its event_id."""
    triaged = _triaged_state()
    cold = _triaged_state(genealogy_skipped=True, genealogy_skip_reason="cold_start")
    event_id = uuid.uuid4()
    call_order: list[str] = []

    monkeypatch.setattr(brain_pipeline, "triage_node", AsyncMock(return_value=triaged))
    monkeypatch.setattr(brain_pipeline, "embed_and_search_node", AsyncMock(return_value=cold))

    async def _fake_assign(state, *, session):
        call_order.append("assign")
        return {**state, "event_id": event_id}

    async def _fake_save(state, *, session, flush=True):
        call_order.append("save")
        assert state["event_id"] == event_id
        return {**state, "saved": True}

    monkeypatch.setattr(brain_pipeline, "assign_event_node", _fake_assign)
    monkeypatch.setattr(brain_pipeline, "save_node", _fake_save)

    result = await brain_pipeline.run_brain_pipeline("x", "https://e.com", MagicMock())

    assert call_order == ["assign", "save"]
    assert result["saved"] is True


def _begin_nested_session() -> MagicMock:
    session = MagicMock()
    session.begin_nested = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=None),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    session.flush = AsyncMock()
    return session


@pytest.mark.asyncio
async def test_batch_pipeline_assigns_before_saving_each_item(monkeypatch):
    """Stage 4: assign_event_node runs immediately before save_node per item."""
    state = _batch_state(genealogy_skipped=True, genealogy_skip_reason="cold_start")

    monkeypatch.setattr(
        brain_pipeline, "batch_triage_states", AsyncMock(return_value=[state])
    )
    monkeypatch.setattr(
        brain_pipeline, "batch_embed_and_search_node", AsyncMock(return_value=[state])
    )

    event_id = uuid.uuid4()
    call_order: list[str] = []

    async def _fake_assign(s, *, session):
        call_order.append("assign")
        return {**s, "event_id": event_id}

    async def _fake_save(s, *, session, flush=True):
        call_order.append("save")
        assert s["event_id"] == event_id
        return {**s, "saved": True}

    monkeypatch.setattr(brain_pipeline, "assign_event_node", _fake_assign)
    monkeypatch.setattr(brain_pipeline, "save_node", _fake_save)

    results = await brain_pipeline.run_batch_brain_pipeline([_item()], _begin_nested_session())

    assert len(results) == 1
    assert call_order == ["assign", "save"]
    assert results[0]["saved"] is True


@pytest.mark.asyncio
async def test_batch_pipeline_forwards_flush_false_through_assignment(monkeypatch):
    """Stage 4 must still call save_node with flush=False through the
    assignment helper — the savepoint block does its own explicit flush, so a
    duplicate flush here would double round-trips at batch scale."""
    state = _batch_state(genealogy_skipped=True, genealogy_skip_reason="cold_start")

    monkeypatch.setattr(
        brain_pipeline, "batch_triage_states", AsyncMock(return_value=[state])
    )
    monkeypatch.setattr(
        brain_pipeline, "batch_embed_and_search_node", AsyncMock(return_value=[state])
    )
    monkeypatch.setattr(
        brain_pipeline,
        "assign_event_node",
        AsyncMock(side_effect=lambda s, *, session: {**s, "event_id": None}),
    )
    save_mock = AsyncMock(side_effect=lambda s, *, session, flush=True: {**s, "saved": True})
    monkeypatch.setattr(brain_pipeline, "save_node", save_mock)

    results = await brain_pipeline.run_batch_brain_pipeline([_item()], _begin_nested_session())

    assert len(results) == 1
    save_mock.assert_awaited_once()
    assert save_mock.await_args.kwargs["flush"] is False


@pytest.mark.asyncio
async def test_batch_pipeline_saves_in_published_at_then_url_order(monkeypatch):
    """Determinism (parent AC): Stage 4 must process items sorted by
    (published_at, source_url), not the order the batch happened to arrive in
    — a later document's assignment must be able to see an earlier one's
    freshly-created event."""
    later = _batch_state(
        source_url="https://example.com/b",
        published_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
        genealogy_skipped=True,
        genealogy_skip_reason="cold_start",
    )
    earlier = _batch_state(
        source_url="https://example.com/a",
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        genealogy_skipped=True,
        genealogy_skip_reason="cold_start",
    )

    # Feed in reverse-of-sorted order to prove the sort (not input order) wins.
    monkeypatch.setattr(
        brain_pipeline, "batch_triage_states", AsyncMock(return_value=[later, earlier])
    )
    monkeypatch.setattr(
        brain_pipeline,
        "batch_embed_and_search_node",
        AsyncMock(return_value=[later, earlier]),
    )
    monkeypatch.setattr(
        brain_pipeline,
        "assign_event_node",
        AsyncMock(side_effect=lambda s, *, session: {**s, "event_id": None}),
    )

    save_order: list[str] = []

    async def _fake_save(state, *, session, flush=True):
        save_order.append(state["source_url"])
        return {**state, "saved": True}

    monkeypatch.setattr(brain_pipeline, "save_node", _fake_save)

    await brain_pipeline.run_batch_brain_pipeline(
        [_item(url="https://example.com/b"), _item(url="https://example.com/a")],
        _begin_nested_session(),
    )

    assert save_order == ["https://example.com/a", "https://example.com/b"]


@pytest.mark.asyncio
async def test_assign_then_save_names_a_newly_created_event(monkeypatch):
    """새 사건이 생기면 명명 훅이 그 사건 id로 한 번 불린다."""
    event_id = uuid.uuid4()

    async def _save(state, session, flush=True):
        return {**state, "saved": True, "created_event_id": event_id}

    monkeypatch.setattr(
        brain_pipeline, "assign_event_node", AsyncMock(side_effect=lambda s, session: s)
    )
    monkeypatch.setattr(brain_pipeline, "save_node", _save)
    naming = AsyncMock(return_value=True)
    monkeypatch.setattr(brain_pipeline, "apply_event_naming", naming)

    session = _begin_nested_session()
    await brain_pipeline._assign_then_save(
        {"source_url": "u", "raw_text": "T\nbody", "summary": "s"}, session=session
    )
    assert naming.await_args.args[1] == event_id


@pytest.mark.asyncio
async def test_assign_then_save_skips_naming_when_no_event_was_created(monkeypatch):
    async def _save(state, session, flush=True):
        return {**state, "saved": True, "created_event_id": None}

    monkeypatch.setattr(
        brain_pipeline, "assign_event_node", AsyncMock(side_effect=lambda s, session: s)
    )
    monkeypatch.setattr(brain_pipeline, "save_node", _save)
    naming = AsyncMock(return_value=True)
    monkeypatch.setattr(brain_pipeline, "apply_event_naming", naming)

    session = _begin_nested_session()
    await brain_pipeline._assign_then_save(
        {"source_url": "u", "raw_text": "T\nbody", "summary": "s"}, session=session
    )
    naming.assert_not_awaited()


def test_attach_extracted_names_passes_the_first_line_as_title(monkeypatch):
    """제목은 저장될 제목과 같은 규칙(첫 줄)으로 추출기에 넘어간다 (ARG-302)."""
    extract_mock = MagicMock(return_value=[[], []])
    monkeypatch.setattr(brain_pipeline, "extract_names", extract_mock)

    states = [
        _triaged_state(raw_text="Introducing OpenAI Frontier\nbody text"),
        _triaged_state(raw_text="Second Headline\nmore"),
        _triaged_state(raw_text="junk", is_valid=False),
    ]
    brain_pipeline._attach_extracted_names(states)

    extract_mock.assert_called_once_with(
        ["Introducing OpenAI Frontier\nbody text", "Second Headline\nmore"],
        titles=["Introducing OpenAI Frontier", "Second Headline"],
    )


@pytest.mark.asyncio
async def test_assign_then_save_passes_the_body_as_evidence(monkeypatch):
    """ARG-310: 새 사건 명명 근거에 기사 본문이 실린다."""

    async def _save(state, session, flush=True):
        return {**state, "saved": True, "created_event_id": uuid.uuid4()}

    monkeypatch.setattr(
        brain_pipeline, "assign_event_node", AsyncMock(side_effect=lambda s, session: s)
    )
    monkeypatch.setattr(brain_pipeline, "save_node", _save)
    naming = AsyncMock(return_value=True)
    monkeypatch.setattr(brain_pipeline, "apply_event_naming", naming)

    await brain_pipeline._assign_then_save(
        {"source_url": "u", "raw_text": "T\nthe full body", "summary": "s"},
        session=_begin_nested_session(),
    )
    doc = naming.await_args.args[2][0]
    assert doc.body == "T\nthe full body"


@pytest.mark.asyncio
async def test_assign_then_save_passes_source_and_extracted_names_not_the_item_summary(
    monkeypatch,
):
    """ARG-308: 기사별 요약은 빼고, 출처와 뽑힌 이름 원문을 싣는다."""
    from argos.brain.entity_extraction import ExtractedName

    async def _save(state, session, flush=True):
        return {**state, "saved": True, "created_event_id": uuid.uuid4()}

    monkeypatch.setattr(
        brain_pipeline, "assign_event_node", AsyncMock(side_effect=lambda s, session: s)
    )
    monkeypatch.setattr(brain_pipeline, "save_node", _save)
    naming = AsyncMock(return_value=True)
    monkeypatch.setattr(brain_pipeline, "apply_event_naming", naming)

    await brain_pipeline._assign_then_save(
        {
            "source_url": "https://anthropic.com/news/duet",
            "raw_text": "Claude Duet\nbody",
            "summary": "ITEM SUMMARY",
            "digest": "ITEM DIGEST",
            "entity_names_extracted": [
                ExtractedName(canonical="claude duet", surface="Claude Duet"),
                ExtractedName(canonical="anthropic", surface="Anthropic"),
            ],
        },
        session=_begin_nested_session(),
    )
    doc = naming.await_args.args[2][0]
    assert doc.summary is None
    assert doc.source == "https://anthropic.com/news/duet"
    assert doc.names == ("Claude Duet", "Anthropic")


@pytest.mark.asyncio
async def test_assign_then_save_keeps_the_save_when_naming_raises(monkeypatch):
    """명명이 터져도 저장·배정 결과는 그대로다 (폴백 제목 유지)."""
    event_id = uuid.uuid4()

    async def _save(state, session, flush=True):
        return {**state, "saved": True, "created_event_id": event_id, "event_id": event_id}

    monkeypatch.setattr(
        brain_pipeline, "assign_event_node", AsyncMock(side_effect=lambda s, session: s)
    )
    monkeypatch.setattr(brain_pipeline, "save_node", _save)
    monkeypatch.setattr(
        brain_pipeline, "apply_event_naming", AsyncMock(side_effect=RuntimeError("boom"))
    )

    saved = await brain_pipeline._assign_then_save(
        {"source_url": "u", "raw_text": "T\nbody"}, session=_begin_nested_session()
    )
    assert saved["saved"] is True
    assert saved["event_id"] == event_id


@pytest.mark.asyncio
async def test_single_pipeline_unloads_the_summary_model_after_naming(
    monkeypatch, event_summary_unloads
):
    triaged = _triaged_state()
    cold = _triaged_state(genealogy_skipped=True)
    monkeypatch.setattr(brain_pipeline, "triage_node", AsyncMock(return_value=triaged))
    monkeypatch.setattr(brain_pipeline, "embed_and_search_node", AsyncMock(return_value=cold))
    monkeypatch.setattr(
        brain_pipeline, "assign_event_node", AsyncMock(side_effect=lambda s, session: s)
    )

    async def _save(state, *, session, flush=True):
        return {**state, "saved": True, "created_event_id": uuid.uuid4()}

    monkeypatch.setattr(brain_pipeline, "save_node", _save)
    monkeypatch.setattr(brain_pipeline, "apply_event_naming", AsyncMock(return_value=False))

    result = await brain_pipeline.run_brain_pipeline(
        "x", "https://e.com", _begin_nested_session()
    )

    # 명명이 실패(False)해도 저장 결과는 같고, 요약 모델은 내려간다.
    assert result["saved"] is True
    assert event_summary_unloads == ["large"]


@pytest.mark.asyncio
async def test_single_pipeline_does_not_unload_when_no_event_was_created(
    monkeypatch, event_summary_unloads
):
    cold = _triaged_state(genealogy_skipped=True)
    monkeypatch.setattr(brain_pipeline, "triage_node", AsyncMock(return_value=_triaged_state()))
    monkeypatch.setattr(brain_pipeline, "embed_and_search_node", AsyncMock(return_value=cold))
    monkeypatch.setattr(
        brain_pipeline, "assign_event_node", AsyncMock(side_effect=lambda s, session: s)
    )
    monkeypatch.setattr(
        brain_pipeline,
        "save_node",
        AsyncMock(side_effect=lambda s, session, flush=True: {**s, "saved": True}),
    )

    await brain_pipeline.run_brain_pipeline("x", "https://e.com", _begin_nested_session())

    assert event_summary_unloads == []


@pytest.mark.asyncio
async def test_unload_failure_is_swallowed(monkeypatch):
    class _Boom:
        async def unload(self, role):
            raise RuntimeError("ollama down")

    monkeypatch.setattr(brain_pipeline, "get_event_summary_llm_client", lambda: _Boom())
    await brain_pipeline._unload_event_summary_model()  # must not raise


@pytest.mark.asyncio
@pytest.mark.parametrize("creates_event, expected", [(True, ["large"]), (False, [])])
async def test_batch_pipeline_unloads_the_summary_model_only_after_naming(
    monkeypatch, event_summary_unloads, creates_event, expected
):
    state = _batch_state(
        source_url="https://example.com/a",
        genealogy_skipped=True,
        genealogy_skip_reason="cold_start",
    )
    monkeypatch.setattr(brain_pipeline, "batch_triage_states", AsyncMock(return_value=[state]))
    monkeypatch.setattr(
        brain_pipeline, "batch_embed_and_search_node", AsyncMock(return_value=[state])
    )
    monkeypatch.setattr(
        brain_pipeline,
        "assign_event_node",
        AsyncMock(side_effect=lambda s, *, session: {**s, "event_id": None}),
    )

    async def _fake_save(state, *, session, flush=True):
        return {
            **state,
            "saved": True,
            "created_event_id": uuid.uuid4() if creates_event else None,
        }

    monkeypatch.setattr(brain_pipeline, "save_node", _fake_save)
    monkeypatch.setattr(brain_pipeline, "apply_event_naming", AsyncMock(return_value=True))

    await brain_pipeline.run_batch_brain_pipeline(
        [_item(url="https://example.com/a")], _begin_nested_session()
    )

    assert event_summary_unloads == expected


# ---------------------------------------------------------------------------
# ARG-323: 기사-기사 계보 단계는 공용 파이프라인에서 떼어냈다
# ---------------------------------------------------------------------------


@pytest.fixture
def large_model_calls(monkeypatch):
    """Ollama 큰 모델 호출(prewarm/query/unload)을 가장 낮은 층에서 기록한다.

    계보 노드가 어떤 이름으로 다시 연결되더라도 여기서 잡힌다 — 이름을 직접
    패치하는 것보다 단단한 보호선이다. 호출되면 안 되므로 기록만 하고 돌려준다.
    """
    from argos.brain import llm_client as llm_module
    from argos.brain.nodes import genealogist as genealogist_module

    calls: list[str] = []

    async def _prewarm(self, *args, **kwargs):
        calls.append("prewarm")

    async def _query(self, *args, **kwargs):
        calls.append("query")
        return "{}"

    async def _unload(self, *args, **kwargs):
        calls.append("unload")

    async def _boom(*args, **kwargs):
        raise AssertionError("genealogist_node must not run (ARG-323)")

    monkeypatch.setattr(llm_module.OllamaClient, "prewarm", _prewarm)
    monkeypatch.setattr(llm_module.OllamaClient, "query", _query)
    monkeypatch.setattr(llm_module.OllamaClient, "unload", _unload)
    monkeypatch.setattr(genealogist_module, "genealogist_node", _boom)
    return calls


def _no_names(documents, titles=None):
    return [[] for _ in documents]


def _begin_nested_ok_session() -> MagicMock:
    session = MagicMock()
    session.begin_nested = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=None),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    session.flush = AsyncMock()
    return session


@pytest.mark.asyncio
async def test_run_brain_pipeline_never_runs_genealogy_for_high_trust_item(
    monkeypatch, large_model_calls
):
    warm = _triaged_state(
        trust_score=0.9,
        related_tech_ids=["abc"],
        extracted_info={"similar_items": [{"id": "abc", "title": "t"}]},
    )
    monkeypatch.setattr(brain_pipeline, "triage_node", AsyncMock(return_value=warm))
    monkeypatch.setattr(brain_pipeline, "embed_and_search_node", AsyncMock(return_value=warm))
    monkeypatch.setattr(brain_pipeline, "extract_names", _no_names)
    monkeypatch.setattr(
        brain_pipeline, "assign_event_node", AsyncMock(side_effect=lambda s, session: s)
    )
    monkeypatch.setattr(
        brain_pipeline,
        "save_node",
        AsyncMock(side_effect=lambda s, session, flush=True: {**s, "saved": True}),
    )

    result = await brain_pipeline.run_brain_pipeline("x", "https://e.com", MagicMock())

    assert large_model_calls == []
    assert result["saved"] is True
    assert result["succession_result"] is None


@pytest.mark.asyncio
async def test_batch_pipeline_never_runs_genealogy_for_high_trust_items(
    monkeypatch, large_model_calls
):
    states = [
        _batch_state(
            source_url=f"https://example.com/{n}",
            trust_score=0.9,
            related_tech_ids=["abc"],
        )
        for n in range(2)
    ]
    monkeypatch.setattr(brain_pipeline, "batch_triage_states", AsyncMock(return_value=states))
    monkeypatch.setattr(
        brain_pipeline, "batch_embed_and_search_node", AsyncMock(return_value=states)
    )
    monkeypatch.setattr(brain_pipeline, "extract_names", _no_names)
    monkeypatch.setattr(
        brain_pipeline, "assign_event_node", AsyncMock(side_effect=lambda s, session: s)
    )
    monkeypatch.setattr(
        brain_pipeline,
        "save_node",
        AsyncMock(side_effect=lambda s, session, flush=True: {**s, "saved": True}),
    )

    results = await brain_pipeline.run_batch_brain_pipeline(
        [_item(f"https://example.com/{n}") for n in range(2)], _begin_nested_ok_session()
    )

    assert large_model_calls == []
    assert [r["saved"] for r in results] == [True, True]
    assert all(r["succession_result"] is None for r in results)


@pytest.mark.asyncio
async def test_batch_pipeline_low_trust_item_saved_without_skip_tag(monkeypatch):
    low = _batch_state(trust_score=0.1, related_tech_ids=["abc"])
    monkeypatch.setattr(brain_pipeline, "batch_triage_states", AsyncMock(return_value=[low]))
    monkeypatch.setattr(
        brain_pipeline, "batch_embed_and_search_node", AsyncMock(return_value=[low])
    )
    monkeypatch.setattr(brain_pipeline, "extract_names", _no_names)
    monkeypatch.setattr(
        brain_pipeline, "assign_event_node", AsyncMock(side_effect=lambda s, session: s)
    )
    seen: list[dict] = []

    async def _fake_save(state, *, session, flush=True):
        seen.append(state)
        return {**state, "saved": True}

    monkeypatch.setattr(brain_pipeline, "save_node", _fake_save)

    await brain_pipeline.run_batch_brain_pipeline([_item()], _begin_nested_ok_session())

    assert seen[0]["trust_score"] == 0.1
    assert seen[0]["genealogy_skipped"] is False
    assert seen[0]["genealogy_skip_reason"] is None


@pytest.mark.asyncio
async def test_assignment_input_is_the_embed_output(monkeypatch):
    embedded = _batch_state(
        trust_score=0.4,
        summary="요약",
        extracted_info={"similar_items": []},
        published_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(
        brain_pipeline, "batch_triage_states", AsyncMock(return_value=[embedded])
    )
    monkeypatch.setattr(
        brain_pipeline, "batch_embed_and_search_node", AsyncMock(return_value=[embedded])
    )
    monkeypatch.setattr(brain_pipeline, "extract_names", _no_names)
    seen: list[dict] = []

    async def _fake_assign(state, *, session):
        seen.append(state)
        return state

    monkeypatch.setattr(brain_pipeline, "assign_event_node", _fake_assign)
    monkeypatch.setattr(
        brain_pipeline,
        "save_node",
        AsyncMock(side_effect=lambda s, session, flush=True: {**s, "saved": True}),
    )

    await brain_pipeline.run_batch_brain_pipeline([_item()], _begin_nested_ok_session())

    for key in ("extracted_info", "trust_score", "summary", "published_at"):
        assert seen[0][key] == embedded[key]


def test_brain_pipeline_has_no_genealogy_wiring():
    import inspect

    assert not hasattr(brain_pipeline, "genealogist_node")
    assert not hasattr(brain_pipeline, "get_genealogist_llm_client")
    assert "on_genealogy_item_done" not in inspect.signature(
        brain_pipeline.run_batch_brain_pipeline
    ).parameters
