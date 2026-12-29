"""ARG-350: 사건 상세 "이 사건에 다른 소식이 섞였어요" 라우트·템플릿. DB 없음."""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from starlette.testclient import TestClient

from argos.models.tech_item import CategoryType
from argos.services.classification_report import ReportError
from argos.web.app import _get_session, build_web_app
from argos.web.services.deep_analysis import DeepAnalysisView
from argos.web.services.event_detail import EventDetailView, EvidenceDoc

GENERIC = "반영하지 못했어요. 잠시 뒤 다시 시도해 주세요."
ITEM = "이 사건에 다른 소식이 섞였어요"


class _FakeSession:
    def add(self, obj) -> None:
        return None

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None


class _World:
    def __init__(self) -> None:
        self.event_id = uuid.uuid4()
        self.report_id = uuid.uuid4()
        self.calls: list = []
        self.undone: list = []
        self.fail: Exception | None = None


def _client(monkeypatch, world: _World) -> TestClient:
    app = build_web_app()

    async def _fake_session():
        yield _FakeSession()

    app.dependency_overrides[_get_session] = _fake_session

    async def _resolve(session, event_id):
        return event_id

    async def _fetch(session, event_id):
        doc = EvidenceDoc(
            id=uuid.uuid4(), title="기사 하나", source_url="https://example.com/a",
            domain="example.com", reported_at=datetime(2026, 10, 1, tzinfo=timezone.utc),
            is_first=True, image_url=None, summary=None,
        )
        return EventDetailView(
            id=event_id, title="사건 제목", summary="요약", documents=[doc], rep_id=None,
            category=CategoryType.MAINSTREAM, trust_score=0.8, image_url=None, sections=(),
        )

    async def _chips(session, event_ids):
        return {}

    async def _deep(session, event_id, doc_ids):
        return DeepAnalysisView(
            event_id=event_id, sections=(), analyzed_at=None, doc_count=None,
            status=None, can_start=True,
        )

    async def _report(session, event_id):
        if world.fail:
            raise world.fail
        world.calls.append(event_id)
        return world.report_id

    async def _undo(session, report_id):
        if world.fail:
            raise world.fail
        world.undone.append(report_id)
        return SimpleNamespace(kind="MixedEvent", entity_id=None, other_entity_id=None)

    for name, fn in (
        ("resolve_event", _resolve),
        ("fetch_event_detail", _fetch),
        ("fetch_event_tech_chips", _chips),
        ("load_deep_analysis_view", _deep),
        ("report_mixed_event", _report),
        ("undo_report", _undo),
    ):
        monkeypatch.setattr(f"argos.web.app.{name}", fn)
    return TestClient(app, raise_server_exceptions=False)


def _button(html: str, needle: str) -> str:
    return next(b for b in re.findall(r"<button[^>]*>", html) if needle in b)


def _post(client: TestClient, event_id):
    return client.post(f"/event/{event_id}/report/mixed")


def test_event_page_has_more_menu_item(monkeypatch):
    w = _World()
    body = _client(monkeypatch, w).get(f"/event/{w.event_id}").text

    assert 'class="more-menu"' in body and ITEM in body
    button = _button(body, "/report/mixed")
    assert f'hx-post="/event/{w.event_id}/report/mixed"' in button
    assert "data-report-action" in button
    assert 'hx-target="#report-confirm"' in button and 'hx-swap="innerHTML"' in button
    assert 'id="report-confirm"' in body and 'id="report-error"' in body
    assert "신고됨" not in body
    assert w.calls == []


def test_post_mixed_shows_recorded_and_undo_targeting_confirm_slot(monkeypatch):
    w = _World()
    resp = _post(_client(monkeypatch, w), w.event_id)

    assert resp.status_code == 200
    assert resp.headers["HX-Retarget"] == "#report-confirm"
    assert "기록했어요" in resp.text and "되돌리기" in resp.text and "<html" not in resp.text
    undo = _button(resp.text, f"/reports/{w.report_id}/undo")
    assert 'hx-target="#report-confirm"' in undo and 'hx-swap="innerHTML"' in undo
    assert "data-report-action" in undo
    assert w.calls == [w.event_id]


def test_undo_mixed_returns_flash_only(monkeypatch):
    w = _World()
    resp = _client(monkeypatch, w).post(f"/reports/{w.report_id}/undo")

    assert resp.status_code == 200
    assert resp.headers["HX-Retarget"] == "#report-confirm"
    assert resp.headers["HX-Reswap"] == "innerHTML"
    assert "되돌렸어요" in resp.text and "/undo" not in resp.text
    assert "<article" not in resp.text and "<html" not in resp.text
    assert w.undone == [w.report_id]


def test_mixed_failure_and_unknown_event_show_one_line(monkeypatch):
    w = _World()
    client = _client(monkeypatch, w)

    def _assert_line(resp, message: str) -> None:
        assert resp.status_code == 200
        assert resp.headers["HX-Retarget"] == "#report-error"
        assert message in resp.text and resp.text.count("<p") == 1
        assert "/undo" not in resp.text and "boom" not in resp.text

    _assert_line(_post(client, "not-a-uuid"), "이 사건을 찾을 수 없어요.")
    w.fail = ReportError("이 사건을 찾을 수 없어요.")
    _assert_line(_post(client, w.event_id), "이 사건을 찾을 수 없어요.")
    w.fail = RuntimeError("boom")
    _assert_line(_post(client, w.event_id), GENERIC)
    assert w.calls == []
    assert client.get(f"/event/{w.event_id}").status_code == 200


def test_event_page_other_actions_unchanged(monkeypatch):
    w = _World()
    body = _client(monkeypatch, w).get(f"/event/{w.event_id}").text

    assert f"/event/{w.event_id}/deep-analysis" in body
    assert "앱에서 읽기" in body and 'class="back-link"' in body
    assert f'data-event-id="{w.event_id}"' in body


def test_flash_is_cleared_before_htmx_saves_history():
    """뒤로 가기 사본에서 살아난 #app-flash의 "되돌리기"는 눌리지 않는다."""
    js = (Path(__file__).parents[2] / "src/argos/web/static/js/report-menu.js").read_text()
    assert re.search(r'"htmx:beforeHistorySave"[\s\S]{0,200}?app-flash[\s\S]{0,100}?textContent = ""', js)
