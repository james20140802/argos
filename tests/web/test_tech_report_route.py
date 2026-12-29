"""ARG-346: 기술 페이지 "분류가 틀렸어요" 라우트·템플릿. DB 없음."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import replace
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from argos.web.app import _get_session, build_web_app
from argos.web.services.similar import SimilarTech
from argos.web.services.technology import (
    BranchChoiceGroup,
    BranchRef,
    TechPageView,
    TechRef,
)

GENERIC = "반영하지 못했어요. 잠시 뒤 다시 시도해 주세요."


class _FakeSession:
    def __init__(self) -> None:
        self.rollbacks = 0

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        self.rollbacks += 1


class _World:
    """신고 전후로 갈래가 바뀌는 가짜 저장소."""

    def __init__(self) -> None:
        self.entity_id = uuid.uuid4()
        self.parent = BranchRef(id=uuid.uuid4(), name="위갈래 하나")
        self.old = BranchRef(id=uuid.uuid4(), name="옛 아래 갈래")
        self.new = BranchRef(id=uuid.uuid4(), name="새 아래 갈래")
        self.path: tuple = (self.parent, self.old)
        self.choice: str | None = str(self.old.id)
        self.report_id = uuid.uuid4()
        self.calls: list = []
        self.neighbor_id = uuid.uuid4()
        self.blocked: list = []
        self.not_tech: list = []
        self.alias_refs: tuple = ()
        self.merged: list = []
        self.kind = None
        self.report_entity_id = self.entity_id
        self.aliases: dict = {}  # 저장된 id -> 그 사이 바뀐 대표 id
        self.undone: list = []
        self.fail: Exception | None = None
        self.page_fail = False
        self.groups: tuple = (BranchChoiceGroup(parent=self.parent, children=(self.old, self.new)),)
        self.session = _FakeSession()

    def view(self) -> TechPageView:
        return TechPageView(
            entity_id=self.entity_id, name="Claude Duet", description=None,
            branch_path=self.path, aliases=(), events=(), alias_refs=self.alias_refs,
        )


def _client(monkeypatch, world: _World) -> TestClient:
    app = build_web_app()

    async def _fake_session():
        yield world.session

    app.dependency_overrides[_get_session] = _fake_session

    async def _resolve(session, entity_id):
        if entity_id in world.aliases:
            return world.aliases[entity_id]
        if entity_id in world.aliases.values():
            return entity_id
        if entity_id == world.entity_id or entity_id.int == 1:  # int 1 = 별칭 주소
            return world.entity_id
        if entity_id == world.neighbor_id:
            return world.neighbor_id
        return None

    async def _fetch(session, canonical_id):
        if world.page_fail:
            raise RuntimeError("page boom")
        return replace(world.view(), entity_id=canonical_id)

    async def _similar(session, canonical_id):
        if world.blocked:
            return ()
        return (
            SimilarTech(entity_id=world.neighbor_id, name="이웃", branch=world.new, latest_event=None),
        )

    async def _block(session, entity_id, other_id):
        if world.fail:
            raise world.fail
        world.blocked.append((entity_id, other_id))
        return world.report_id

    async def _mixed(session, tech, similar):
        return ()

    async def _choices(session):
        if world.fail:
            raise world.fail
        return world.groups

    async def _current(session, canonical_id):
        return world.choice

    async def _report(session, entity_id, branch_id):
        if world.fail:
            raise world.fail
        world.calls.append((entity_id, branch_id))
        world.path = () if branch_id is None else (world.parent, world.new)
        return world.report_id

    async def _not_tech(session, entity_id):
        if world.fail:
            raise world.fail
        world.not_tech.append(entity_id)
        return world.report_id

    async def _merge(session, entity_id, alias_id):
        if world.fail:
            raise world.fail
        world.merged.append((entity_id, alias_id))
        if alias_id is not None:
            world.alias_refs = ()
        return world.report_id

    async def _undo(session, report_id):
        if world.fail:
            raise world.fail
        world.undone.append(report_id)
        world.path = (world.parent, world.old)
        other = world.neighbor_id if world.report_entity_id == world.entity_id else world.entity_id
        return type(
            "R", (), {
                "entity_id": world.report_entity_id,
                "other_entity_id": other,
                "kind": world.kind,
            }
        )()

    for name, fake in (
        ("resolve_canonical_id", _resolve),
        ("fetch_tech_page", _fetch),
        ("fetch_similar_techs", _similar),
        ("fetch_mixed_timeline", _mixed),
        ("fetch_branch_choices", _choices),
        ("fetch_current_choice", _current),
        ("report_wrong_branch", _report),
        ("report_not_similar", _block),
        ("report_not_technology", _not_tech),
        ("report_wrongly_merged", _merge),
        ("undo_report", _undo),
    ):
        monkeypatch.setattr(f"argos.web.app.{name}", fake)
    return TestClient(app, raise_server_exceptions=False)


def _url(world, branch="new") -> str:
    value = {"new": str(world.new.id), "none": "none"}.get(branch, branch)
    return f"/tech/{world.entity_id}/report/branch?branch_id={value}"


def _button(body: str, needle: str) -> str:
    at = body.index(needle)
    return body[body.rindex("<button", 0, at) : body.index("</button>", at)]


def test_page_has_more_menu_with_wrong_branch_item(monkeypatch):
    w = _World()
    body = _client(monkeypatch, w).get(f"/tech/{w.entity_id}").text
    for needle in (
        'aria-label="더보기"', "분류가 틀렸어요", 'id="report-flash"', 'aria-live="polite"',
        'id="tech-page"', 'id="report-panel"', f'hx-get="/tech/{w.entity_id}/report/branch"',
        "report-menu.js",
    ):
        assert needle in body, needle
    assert "반영했어요" not in body


def test_picker_groups_children_under_parents_and_ends_with_none(monkeypatch):
    w = _World()
    resp = _client(monkeypatch, w).get(f"/tech/{w.entity_id}/report/branch")
    assert resp.status_code == 200
    body = resp.text
    assert "<html" not in body
    assert body.index("위갈래 하나") < body.index("옛 아래 갈래") < body.index("새 아래 갈래") < body.index("해당 없음")
    assert body.count('aria-current="true"') == 1
    assert 'aria-current="true"' in _button(body, f"branch_id={w.old.id}")
    assert body.count('hx-disabled-elt="this"') == 3
    assert body.count('hx-target="#tech-page"') == 3


def test_picker_marks_reported_none(monkeypatch):
    w = _World()
    w.choice = "none"
    body = _client(monkeypatch, w).get(f"/tech/{w.entity_id}/report/branch").text
    assert 'aria-current="true"' in _button(body, "branch_id=none")


def test_picker_without_branches_shows_only_none(monkeypatch):
    w = _World()
    w.groups, w.choice = (), None
    body = _client(monkeypatch, w).get(f"/tech/{w.entity_id}/report/branch").text
    assert "해당 없음" in body and body.count("<button") == 1


def test_post_returns_page_with_new_branch_confirmation_and_undo_link(monkeypatch):
    w = _World()
    resp = _client(monkeypatch, w).post(_url(w))
    assert resp.status_code == 200
    body = resp.text
    for needle in ("반영했어요", "되돌리기", f"/reports/{w.report_id}/undo", "새 아래 갈래", 'id="tech-page"'):
        assert needle in body
    assert "<html" not in body
    assert "HX-Retarget" not in resp.headers
    assert w.calls == [(w.entity_id, w.new.id)]


def test_post_none_shows_unclassified(monkeypatch):
    w = _World()
    body = _client(monkeypatch, w).post(_url(w, "none")).text
    assert "미분류" in body and "반영했어요" in body
    assert w.calls == [(w.entity_id, None)]


def test_undo_returns_page_without_undo_link(monkeypatch):
    w = _World()
    resp = _client(monkeypatch, w).post(f"/reports/{w.report_id}/undo")
    assert resp.status_code == 200
    assert "되돌렸어요" in resp.text and "옛 아래 갈래" in resp.text
    assert "/undo" not in resp.text and "<html" not in resp.text
    assert w.undone == [w.report_id]


@pytest.mark.parametrize("path", ["post", "undo"])
@pytest.mark.parametrize("query,similar", [("?similar=1", True), ("", False), ("?similar=0", False)])
def test_post_keeps_similar_view_from_current_url(monkeypatch, path, query, similar):
    w = _World()
    url = _url(w) if path == "post" else f"/reports/{w.report_id}/undo"
    headers = {"HX-Current-URL": f"http://testserver/tech/{w.entity_id}{query}"}
    body = _client(monkeypatch, w).post(url, headers=headers).text
    start = body.index('id="tech-toggle"')
    tag = body[start : body.index(">", start)]
    assert ('aria-current="true"' in tag) is similar


def _assert_one_line(resp, message: str) -> None:
    assert resp.status_code == 200
    assert resp.headers["HX-Retarget"] == "#report-error"  # 확인·되돌리기 자리는 그대로
    assert resp.headers["HX-Reswap"] == "innerHTML"
    assert resp.text.count('role="alert"') == 1
    assert message in resp.text
    assert "<article" not in resp.text and "<html" not in resp.text


@pytest.mark.parametrize("kind", ["post", "undo", "picker"])
def test_failures_return_one_line_retargeted_to_flash(monkeypatch, kind):
    from argos.services.classification_report import ReportError

    for exc, message in ((RuntimeError("secret boom"), GENERIC), (ReportError("이유 한 줄"), "이유 한 줄")):
        w = _World()
        w.fail = exc
        client = _client(monkeypatch, w)
        if kind == "post":
            resp = client.post(_url(w))
        elif kind == "undo":
            resp = client.post(f"/reports/{w.report_id}/undo")
        else:
            resp = client.get(f"/tech/{w.entity_id}/report/branch")
        _assert_one_line(resp, message)
        assert "secret boom" not in resp.text
        assert w.session.rollbacks >= 1


def test_broken_ids_return_one_line_and_write_nothing(monkeypatch):
    w = _World()
    client = _client(monkeypatch, w)
    _assert_one_line(client.post(_url(w, "garbage")), "고를 수 없는 갈래예요.")
    _assert_one_line(client.post(f"/tech/{w.entity_id}/report/branch"), "고를 수 없는 갈래예요.")
    for bad in (uuid.uuid4(), "not-a-uuid"):
        _assert_one_line(client.post(f"/tech/{bad}/report/branch?branch_id=none"), "이 기술을 찾을 수 없어요.")
        _assert_one_line(client.get(f"/tech/{bad}/report/branch"), "이 기술을 찾을 수 없어요.")
    _assert_one_line(client.post("/reports/not-a-uuid/undo"), "신고를 찾을 수 없어요.")
    assert w.calls == [] and w.undone == []


def test_page_still_renders_when_report_write_fails(monkeypatch):
    w = _World()
    w.fail = RuntimeError("boom")
    client = _client(monkeypatch, w)
    client.post(_url(w))
    resp = client.get(f"/tech/{w.entity_id}")
    assert resp.status_code == 200 and "분류가 틀렸어요" in resp.text


def test_saved_report_is_still_confirmed_when_page_redraw_fails(monkeypatch):
    """이미 저장된 신고를 '실패'라고 말하지 않는다."""
    w = _World()
    w.page_fail = True
    resp = _client(monkeypatch, w).post(_url(w))
    assert resp.status_code == 200
    assert resp.headers["HX-Retarget"] == "#report-confirm"
    assert "반영했어요" in resp.text and f"/reports/{w.report_id}/undo" in resp.text
    assert 'role="alert"' not in resp.text


def test_alias_post_reports_canonical(monkeypatch):
    w = _World()
    resp = _client(monkeypatch, w).post(f"/tech/{uuid.UUID(int=1)}/report/branch?branch_id={w.new.id}")
    assert resp.status_code == 200 and "반영했어요" in resp.text
    assert w.calls == [(w.entity_id, w.new.id)]


def test_confirmation_and_error_have_separate_slots(monkeypatch):
    w = _World()
    client = _client(monkeypatch, w)
    body = client.get(f"/tech/{w.entity_id}").text
    assert '<div id="report-confirm"></div>' in body
    assert '<div id="report-error"></div>' in body
    after = client.post(_url(w)).text
    assert '<div id="report-error"></div>' in after
    confirm = after[after.index('id="report-confirm"') : after.index('id="report-error"')]
    assert 'tabindex="-1"' in confirm and "되돌리기" in confirm


def test_report_controls_are_synced_and_marked(monkeypatch):
    w = _World()
    client = _client(monkeypatch, w)
    picker = client.get(f"/tech/{w.entity_id}/report/branch").text
    assert picker.count('hx-sync="closest .more-menu:drop"') == 3
    assert picker.count("data-report-action") == 3
    page = client.post(_url(w)).text
    undo = _button(page, "/undo")
    assert "data-report-action" in undo and 'hx-sync="previous .more-menu:drop"' in undo
    assert "data-report-action" in _button(page, "/report/branch")


def test_tech_page_is_kept_out_of_htmx_history_cache(monkeypatch):
    w = _World()
    client = _client(monkeypatch, w)
    for body in (client.get(f"/tech/{w.entity_id}").text, client.post(_url(w)).text):
        tag = body[body.index('<article id="tech-page"') :]
        assert 'hx-history="false"' in tag[: tag.index(">")]


def test_expected_refusal_is_logged_without_traceback(monkeypatch, caplog):
    from argos.services.classification_report import ReportError

    w = _World()
    w.fail = ReportError("이미 되돌린 신고예요.")
    with caplog.at_level("INFO", logger="argos.web"):
        _client(monkeypatch, w).post(f"/reports/{w.report_id}/undo")
    records = [r for r in caplog.records if r.name == "argos.web"]
    assert [r.levelname for r in records] == ["INFO"] and not records[0].exc_info


# --- ARG-347: "이건 비슷하지 않아요" -------------------------------------------


def _similar_url(world) -> str:
    return f"/tech/{world.entity_id}/report/similar/{world.neighbor_id}"


def test_similar_item_has_report_button(monkeypatch):
    w = _World()
    body = _client(monkeypatch, w).get(f"/tech/{w.entity_id}").text
    button = _button(body, "/report/similar/")
    for needle in (
        f'hx-post="{_similar_url(w)}"', 'aria-label="이웃 — 이건 비슷하지 않아요"',
        "data-report-action", 'hx-target="#tech-page"', 'hx-swap="outerHTML"',
        'hx-sync="previous .more-menu:drop"', 'hx-disabled-elt="this"', "이건 비슷하지 않아요",
    ):
        assert needle in button, needle


def test_post_not_similar_redraws_page_with_confirmation_and_undo(monkeypatch):
    w = _World()
    resp = _client(monkeypatch, w).post(_similar_url(w))
    assert resp.status_code == 200
    body = resp.text
    for needle in ("반영했어요", "되돌리기", f"/reports/{w.report_id}/undo", 'id="tech-page"'):
        assert needle in body
    assert "<html" not in body and "/report/similar/" not in body
    assert w.blocked == [(w.entity_id, w.neighbor_id)]


def test_not_similar_failure_keeps_page_and_shows_one_line(monkeypatch):
    from argos.services.classification_report import ReportError

    for exc, message in ((RuntimeError("secret boom"), GENERIC), (ReportError("이유 한 줄"), "이유 한 줄")):
        w = _World()
        w.fail = exc
        resp = _client(monkeypatch, w).post(_similar_url(w))
        _assert_one_line(resp, message)
        assert "secret boom" not in resp.text
    w = _World()
    client = _client(monkeypatch, w)
    for url in (
        f"/tech/{w.entity_id}/report/similar/not-a-uuid",
        f"/tech/not-a-uuid/report/similar/{w.neighbor_id}",
        f"/tech/{w.entity_id}/report/similar/{uuid.uuid4()}",
    ):
        _assert_one_line(client.post(url), "이 기술을 찾을 수 없어요.")
    assert w.blocked == []


@pytest.mark.parametrize("on_other", [True, False])
def test_undo_redraws_the_page_the_reader_is_on(monkeypatch, on_other):
    """B→A가 A→B 신고를 돌려받은 경우, 되돌리기는 지금 보고 있는 B 페이지를 다시 그린다."""
    w = _World()
    shown = w.neighbor_id if on_other else w.entity_id
    headers = {"HX-Current-URL": f"http://testserver/tech/{shown}?similar=0"}
    body = _client(monkeypatch, w).post(f"/reports/{w.report_id}/undo", headers=headers).text
    assert f'data-entity-id="{shown}"' in body and "되돌렸어요" in body


@pytest.mark.parametrize("url_is_stale", [True, False])
def test_undo_finds_the_readers_page_after_stored_name_became_alias(monkeypatch, url_is_stale):
    w = _World()
    old, new = w.neighbor_id, uuid.uuid4()
    w.aliases = {old: new}
    shown = old if url_is_stale else new
    headers = {"HX-Current-URL": f"http://testserver/tech/{shown}"}
    body = _client(monkeypatch, w).post(f"/reports/{w.report_id}/undo", headers=headers).text
    assert f'data-entity-id="{new}"' in body and "되돌렸어요" in body


def test_report_line_is_scrolled_into_view_clear_of_chrome():
    """아래쪽 버튼을 눌러도 확인·오류 한 줄이 보인다(상단 바·하단 탭 바에 안 가리게)."""
    static = Path(__file__).parents[2] / "src/argos/web/static"
    js = (static / "js/report-menu.js").read_text()
    assert 'scrollIntoView({ block: "nearest" })' in js
    assert js.count("reveal(") == 6  # 정의 + 확인 · 서버 오류 · 전송 실패 · 도착 화면의 확인 · 오류
    css = (static / "css/argos.css").read_text()
    assert re.search(r"\.report-flash__line \{ scroll-margin: [^}]*safe-area-inset-top", css)


# --- ARG-348: "이건 기술이 아니에요" -------------------------------------------


def _not_tech_url(world) -> str:
    return f"/tech/{world.entity_id}/report/not-tech"


def _trigger(resp) -> dict:
    raw = resp.headers["HX-Trigger"]
    assert raw.isascii()
    return json.loads(raw)


def test_menu_has_not_technology_item(monkeypatch):
    w = _World()
    body = _client(monkeypatch, w).get(f"/tech/{w.entity_id}").text
    button = _button(body, "/report/not-tech")
    for needle in (
        f'hx-post="{_not_tech_url(w)}"', 'class="more-menu__item"', "data-report-action",
        'hx-swap="none"', 'hx-sync="closest .more-menu:drop"', 'hx-disabled-elt="this"',
        "이건 기술이 아니에요",
    ):
        assert needle in button, needle


def test_post_not_tech_returns_leave_trigger(monkeypatch):
    w = _World()
    resp = _client(monkeypatch, w).post(_not_tech_url(w))
    assert resp.status_code == 200 and resp.text == ""
    assert _trigger(resp) == {
        "report:leave": {"message": "반영했어요", "undo_url": f"/reports/{w.report_id}/undo"}
    }
    assert resp.headers["HX-Reswap"] == "none"
    assert "HX-Retarget" not in resp.headers
    assert w.not_tech == [w.entity_id]


def test_not_tech_failure_keeps_page_and_shows_one_line(monkeypatch):
    from argos.services.classification_report import ReportError

    for exc, message in ((RuntimeError("secret boom"), GENERIC), (ReportError("이유 한 줄"), "이유 한 줄")):
        w = _World()
        w.fail = exc
        resp = _client(monkeypatch, w).post(_not_tech_url(w))
        _assert_one_line(resp, message)
        assert "secret boom" not in resp.text and "HX-Trigger" not in resp.headers
        assert w.session.rollbacks >= 1
    w = _World()
    resp = _client(monkeypatch, w).post("/tech/not-a-uuid/report/not-tech")
    _assert_one_line(resp, "이 기술을 찾을 수 없어요.")
    assert w.not_tech == []


def test_undo_of_not_tech_returns_undone_trigger_without_page(monkeypatch):
    from argos.models.classification_report import ReportKind

    w = _World()
    w.kind = ReportKind.NOT_TECHNOLOGY
    resp = _client(monkeypatch, w).post(f"/reports/{w.report_id}/undo")
    assert resp.status_code == 200 and resp.text == ""
    assert _trigger(resp) == {"report:undone": {"message": "되돌렸어요"}}
    assert w.undone == [w.report_id]


def test_base_has_app_flash_slot(monkeypatch):
    w = _World()
    body = _client(monkeypatch, w).get(f"/tech/{w.entity_id}").text
    slot = '<div id="app-flash" aria-live="polite"></div>'
    assert slot in body
    assert body.index("<main") < body.index(slot) < body.index('id="tech-page"')


# --- ARG-349: "다른 기술이 하나로 합쳐졌어요" -----------------------------------


def _merged_url(world) -> str:
    return f"/tech/{world.entity_id}/report/merged"


def _with_aliases(world) -> tuple:
    world.alias_refs = (
        TechRef(entity_id=uuid.uuid4(), name="Scion-35B"),
        TechRef(entity_id=uuid.uuid4(), name="Scion Two"),
    )
    return world.alias_refs


def test_menu_opens_picker_when_aliases_exist_and_posts_directly_otherwise(monkeypatch):
    w = _World()
    client = _client(monkeypatch, w)
    direct = _button(client.get(f"/tech/{w.entity_id}").text, "/report/merged")
    for needle in (
        f'hx-post="{_merged_url(w)}"', 'hx-target="#tech-page"', 'hx-swap="outerHTML"',
        "data-report-action", 'hx-sync="closest .more-menu:drop"', 'hx-disabled-elt="this"',
        "다른 기술이 하나로 합쳐졌어요",
    ):
        assert needle in direct, needle
    _with_aliases(w)
    body = client.get(f"/tech/{w.entity_id}").text
    opener = _button(body, "/report/merged")
    for needle in (f'hx-get="{_merged_url(w)}"', 'hx-target="#merged-panel"', "data-report-action"):
        assert needle in opener, needle
    assert "hx-post" not in opener and 'id="merged-panel"' in body


def test_picker_lists_aliases_and_writes_nothing(monkeypatch):
    w = _World()
    refs = _with_aliases(w)
    resp = _client(monkeypatch, w).get(_merged_url(w))
    assert resp.status_code == 200 and "<html" not in resp.text
    for ref in refs:
        button = _button(resp.text, f"alias_id={ref.entity_id}")
        for needle in (
            ref.name, "data-report-action", 'hx-target="#tech-page"',
            'hx-sync="closest .more-menu:drop"', 'hx-disabled-elt="this"',
        ):
            assert needle in button, needle
    assert w.merged == []


def test_post_detach_shows_night_notice_and_undo(monkeypatch):
    w = _World()
    ref = _with_aliases(w)[0]
    resp = _client(monkeypatch, w).post(f"{_merged_url(w)}?alias_id={ref.entity_id}")
    assert resp.status_code == 200
    for needle in (
        "반영했어요", "페이지는 다음 밤 처리 뒤에 생깁니다", "되돌리기",
        f"/reports/{w.report_id}/undo", 'id="tech-page"',
    ):
        assert needle in resp.text, needle
    assert w.merged == [(w.entity_id, ref.entity_id)]


def test_record_only_shows_recorded_message(monkeypatch):
    w = _World()
    resp = _client(monkeypatch, w).post(_merged_url(w))
    assert "기록했어요" in resp.text and "반영했어요" not in resp.text
    assert f"/reports/{w.report_id}/undo" in resp.text
    assert w.merged == [(w.entity_id, None)]


def test_merged_failure_keeps_page_and_shows_one_line(monkeypatch):
    from argos.services.classification_report import ReportError

    for exc, message in ((RuntimeError("secret boom"), GENERIC), (ReportError("이유 한 줄"), "이유 한 줄")):
        for method in ("post", "get"):
            w = _World()
            _with_aliases(w)
            client = _client(monkeypatch, w)
            if method == "get":
                async def _boom(session, canonical_id, exc=exc):
                    raise exc

                monkeypatch.setattr("argos.web.app.fetch_tech_page", _boom)
                resp = client.get(_merged_url(w))
            else:
                w.fail = exc
                resp = client.post(f"{_merged_url(w)}?alias_id={uuid.uuid4()}")
            _assert_one_line(resp, message)
            assert "secret boom" not in resp.text
    w = _World()
    client = _client(monkeypatch, w)
    _assert_one_line(client.post(f"{_merged_url(w)}?alias_id=junk"), "뗄 수 없는 이름이에요.")
    _assert_one_line(client.post("/tech/not-a-uuid/report/merged"), "이 기술을 찾을 수 없어요.")
    assert w.merged == []
