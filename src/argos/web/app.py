"""FastAPI app factory for the Argos web layer (ARG-133).

A single `build_web_app()` factory that registers routes, mounts static assets, and wires the
Jinja2 template environment. The factory deliberately does NOT open a
DB connection at construction time — the shared async engine in
`argos.database` is lazy and is only touched by request handlers that
need it. This keeps tests (and release.yml CI, which has no Postgres)
runnable without a live database.

ARG-134 onward will add routes, templates, and static assets; this
foundation only ships /healthz so deployments can probe liveness.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from argos.web.security import SecurityPolicy, install_security
from argos.web.services.activity import fetch_activity
from argos.web.deep_analysis_runner import DeepAnalysisRunner, turn_is_held
from argos.web.services.deep_analysis import (
    claim_deep_analysis,
    load_deep_analysis_view,
    mark_interrupted,
)
from argos.models.event_deep_analysis import DeepAnalysisStatus
from argos.web.services.detail import fetch_item_detail
from argos.web.services.event_detail import fetch_event_detail
from argos.web.services.feed import (
    count_new_since,
    fetch_feed,
    fetch_feed_entry,
    latest_feed_cursor,
    pick_onpage_hero_within_window,
    pin_hero,
    select_hero,
)
from argos.web.services.portfolio import fetch_portfolio
from argos.web.services.similar import (
    MixedEventRef,
    SimilarNews,
    SimilarTech,
    fetch_event_similar_news,
    fetch_mixed_timeline,
    fetch_similar_techs,
)
from argos.web.services.technology import (
    CARD_CHIP_LIMIT,
    TechRef,
    fetch_branch_choices,
    fetch_branch_page,
    fetch_current_choice,
    fetch_event_tech_chips,
    fetch_tech_page,
    resolve_canonical_id,
)
from argos.web.services.settings import (
    EDITABLE_FIELDS,
    apply_settings,
    load_settings_view,
)
from argos.web.services.timeline import ReplaceSuccessor, fetch_timeline, replace_successors

_PACKAGE_DIR = Path(__file__).parent  # noqa: E402 — module-level lazy shims below
_log = logging.getLogger("argos.web")


async def _rollback_quietly(session, what: str) -> None:
    """부가 조회 실패 뒤 트랜잭션을 되돌린다. rollback 실패가 페이지를 깨뜨리지 않게 한다."""
    try:
        await session.rollback()
    except Exception:
        _log.exception("rollback after %s failure also failed", what)


async def _similar_techs_or_empty(session, canonical_id: uuid.UUID) -> tuple[SimilarTech, ...]:
    """'비슷한 역할' 조회(ARG-327). 실패해도 기술 페이지는 영역만 빠지고 열린다."""
    try:
        return await fetch_similar_techs(session, canonical_id)
    except Exception:
        _log.exception("failed to fetch similar techs for %s", canonical_id)
        await _rollback_quietly(session, "similar techs")
        return ()


async def _similar_news_or_empty(
    session, event_id: uuid.UUID, chip_entity_ids
) -> tuple[SimilarNews, ...]:
    """사건 상세의 '비슷한 기술의 최근 소식'(ARG-329). 실패하면 영역만 빠진다."""
    try:
        return await fetch_event_similar_news(session, event_id, chip_entity_ids)
    except Exception:
        _log.exception("failed to fetch similar news for event %s", event_id)
        await _rollback_quietly(session, "similar news")
        return ()


async def _mixed_timeline_or_empty(
    session, tech, similar: tuple[SimilarTech, ...]
) -> Optional[tuple[MixedEventRef, ...]]:
    """섞어 보기 조회(ARG-328). 실패하면 ``None`` — 호출자가 자기 사건으로 폴백한다."""
    try:
        return await fetch_mixed_timeline(
            session, TechRef(entity_id=tech.entity_id, name=tech.name), similar
        )
    except Exception:
        _log.exception("failed to fetch mixed timeline for %s", tech.entity_id)
        await _rollback_quietly(session, "mixed timeline")
        return None


async def _tech_page_context(
    request: Request,
    session,
    parsed_id: uuid.UUID,
    suffix: str,
    not_found,
    similar_param: Optional[str] = None,
):
    """전체 페이지와 타임라인 조각이 같은 값을 만들도록 모은 컨텍스트 (ARG-328).

    다른 이름·없는 기술은 응답(Response)을 돌려준다(``not_found``는 없음 화면 렌더러). 다른 이름의 리다이렉트는
    쿼리 문자열을 보존한다. ``?similar=1``은 정확히 "1"일 때만 켠다. ``similar_param``은
    요청 주소가 페이지 주소가 아닌 신고 POST(ARG-346)가 대신 넘기는 값이다.
    """
    canonical_id = await resolve_canonical_id(session, parsed_id)
    if canonical_id is None:
        return not_found(request)
    if canonical_id != parsed_id:
        query = request.url.query
        return RedirectResponse(
            url=f"/tech/{canonical_id}{suffix}" + (f"?{query}" if query else ""),
            status_code=307,
        )

    tech = await fetch_tech_page(session, canonical_id)
    if tech is None:
        return not_found(request)
    similar = await _similar_techs_or_empty(session, canonical_id)
    if similar_param is None:
        similar_param = request.query_params.get("similar")
    include_similar = bool(similar) and similar_param == "1"
    mixed_events: tuple[MixedEventRef, ...] = ()
    if include_similar:
        mixed = await _mixed_timeline_or_empty(session, tech, similar)
        if mixed is None:
            include_similar = False
        else:
            mixed_events = mixed
    return {
        "tech": tech,
        "similar": similar,
        "include_similar": include_similar,
        "mixed_events": mixed_events,
    }


async def transition_asset(session, tech_id: uuid.UUID, target_status):
    """Lazy shim — delegates to argos.services.asset_transition.

    Defined at module level so tests can monkeypatch ``argos.web.app.transition_asset``
    without triggering an eager ``argos.database`` import at app-construction time.
    """
    from argos.services.asset_transition import (
        transition_asset as _real_transition_asset,
    )

    return await _real_transition_asset(session, tech_id, target_status)


async def report_wrong_branch(
    session, entity_id: uuid.UUID, branch_id: Optional[uuid.UUID]
) -> uuid.UUID:
    """Lazy shim — delegates to argos.services.classification_report (ARG-346)."""
    from argos.services.classification_report import (
        report_wrong_branch as _real_report_wrong_branch,
    )

    return await _real_report_wrong_branch(session, entity_id, branch_id)


async def report_not_similar(session, entity_id: uuid.UUID, other_id: uuid.UUID) -> uuid.UUID:
    """Lazy shim — delegates to argos.services.classification_report (ARG-347)."""
    from argos.services.classification_report import (
        report_not_similar as _real_report_not_similar,
    )

    return await _real_report_not_similar(session, entity_id, other_id)


async def report_not_technology(session, entity_id: uuid.UUID) -> uuid.UUID:
    """Lazy shim — delegates to argos.services.classification_report (ARG-348)."""
    from argos.services.classification_report import (
        report_not_technology as _real_report_not_technology,
    )

    return await _real_report_not_technology(session, entity_id)


async def report_wrongly_merged(
    session, entity_id: uuid.UUID, alias_id: Optional[uuid.UUID]
) -> uuid.UUID:
    """Lazy shim — delegates to argos.services.classification_report (ARG-349)."""
    from argos.services.classification_report import (
        report_wrongly_merged as _real_report_wrongly_merged,
    )

    return await _real_report_wrongly_merged(session, entity_id, alias_id)


async def report_mixed_event(session, event_id: uuid.UUID) -> uuid.UUID:
    """Lazy shim — delegates to argos.services.classification_report (ARG-350)."""
    from argos.services.classification_report import (
        report_mixed_event as _real_report_mixed_event,
    )

    return await _real_report_mixed_event(session, event_id)


async def undo_report(session, report_id: uuid.UUID):
    """Lazy shim — delegates to argos.services.classification_report.undo_report."""
    from argos.services.classification_report import undo_report as _real_undo_report

    return await _real_undo_report(session, report_id)


def _report_error(message: str) -> Exception:
    from argos.services.classification_report import ReportError

    return ReportError(message)


def _report_failure(exc: Exception) -> tuple[str, bool]:
    """(보일 한 줄, 예상한 거절인가). ``ReportError``는 그 문구 그대로, 나머지는 내부
    사정을 드러내지 않는 한 줄."""
    from argos.services.classification_report import ReportError

    if isinstance(exc, ReportError):
        return exc.message, True
    return "반영하지 못했어요. 잠시 뒤 다시 시도해 주세요.", False


async def resolve_event(session, event_id: uuid.UUID) -> uuid.UUID:
    """Lazy shim — delegates to ``argos.services.event_resolution.resolve_event``.

    Module-level so tests can monkeypatch ``argos.web.app.resolve_event``; the
    lazy import keeps ``argos.services`` (which pulls search → database) out of
    the app-construction import graph.
    """
    from argos.services.event_resolution import resolve_event as _real_resolve_event

    return await _real_resolve_event(session, event_id)


async def toggle_asset(
    session, tech_id: uuid.UUID, target_status, *, currently_active: bool = False
):
    """Lazy shim — delegates to argos.services.asset_transition.toggle_asset.

    Kept at module level (like ``transition_asset``) so tests can monkeypatch
    ``argos.web.app.toggle_asset`` without an eager ``argos.database`` import.
    """
    from argos.services.asset_transition import toggle_asset as _real_toggle_asset

    return await _real_toggle_asset(
        session, tech_id, target_status, currently_active=currently_active
    )
_TEMPLATES_DIR = _PACKAGE_DIR / "templates"
_STATIC_DIR = _PACKAGE_DIR / "static"
_ASSETS_DIR = _PACKAGE_DIR / "assets"

_VALID_CATEGORIES = ("Mainstream", "Alpha")
_VALID_SORTS = ("recency", "trust")
# Action contexts that re-render the standalone detail action bar: the item
# page (``detail``, ARG-184) and the event page (``event``, ARG-243).
_DETAIL_CONTEXTS = ("detail", "event")


async def _get_session():
    """Per-request async DB session.

    Imports ``argos.database`` lazily inside the call so that merely
    constructing the app (``build_web_app``) never pulls the DB engine into
    the import graph — release.yml CI runs pytest without Postgres and the
    ``test_build_web_app_does_not_import_argos_database`` guard enforces this.
    """
    from argos.database import get_session as _db_get_session

    async for session in _db_get_session():
        yield session


def _normalize_category(category: Optional[str]) -> Optional[str]:
    """Coerce an arbitrary ?category= value to a valid filter or None (전체)."""
    return category if category in _VALID_CATEGORIES else None


def _normalize_feed_sort(sort: Optional[str]) -> str:
    """Coerce an arbitrary ?sort= value to 'latest' or 'recommended' (ARG-213).

    Deliberately permissive: only a cross-sort *cursor* mismatch is a 400 (see
    ``fetch_feed``) — an unrecognized ``sort`` value here just falls back to
    the recommended default.
    """
    return "latest" if sort == "latest" else "recommended"


async def _load_feed_card_context(session, tech_id: uuid.UUID):
    """Fetch the minimal shape the feed-card partial needs after a transition.

    Returns a mapping with keys (id, title, status, category, image_url,
    summary, trust_score, source_url, asset_id) or None if the tech_item does
    not exist.
    ``asset_id`` (the user_asset row id, ARG-184) is only used by the detail
    page's action bar — to build the /assets/{id}/untrack URL — and is
    ignored by the feed-card partial.
    """
    from sqlalchemy import select

    from argos.models.tech_item import TechItem
    from argos.models.user_asset import UserAsset

    row = (
        await session.execute(
            select(TechItem, UserAsset)
            .join(UserAsset, UserAsset.tech_id == TechItem.id, isouter=True)
            .where(TechItem.id == tech_id)
        )
    ).first()
    if row is None:
        return None
    tech_item, user_asset = row
    return {
        "id": tech_item.id,
        "title": tech_item.title,
        "status": user_asset.status if user_asset else None,
        "category": tech_item.category,
        "image_url": getattr(tech_item, "image_url", None),
        "summary": getattr(tech_item, "summary", None),
        "trust_score": getattr(tech_item, "trust_score", None),
        "source_url": tech_item.source_url,
        "asset_id": user_asset.id if user_asset else None,
    }


async def _resolve_user_asset_tech_id(session, user_asset_id: uuid.UUID):
    """Resolve a user_asset row to its tech_id.

    Returns ``None`` if no row exists.  Lazy DB import keeps the module-level
    import graph free of ``argos.database`` (see the no-DB guard test).
    """
    from sqlalchemy import select

    from argos.models.user_asset import UserAsset

    row = (
        await session.execute(
            select(UserAsset.tech_id).where(UserAsset.id == user_asset_id)
        )
    ).first()
    if row is None:
        return None
    return row[0]


async def _is_replace_successor(
    session, predecessor_tech_id: uuid.UUID, successor_tech_id: uuid.UUID
) -> bool:
    """True iff ``successor_tech_id`` is a ``Replace`` successor of
    ``predecessor_tech_id`` in ``tech_succession``.

    The handoff endpoint verifies this before transitioning so a modified or
    stale ``successor_tech_id`` — the lineage changed after the banner was
    rendered, or a hand-crafted POST — cannot archive the predecessor and Keep
    an unrelated (or self) tech item, which would corrupt the portfolio. Only
    ``Replace`` counts: Enhance/Fork are "also Keep" relations, not handoffs.
    Lazy DB import keeps the module import graph DB-free (see the no-DB guard).
    """
    # A self-handoff is never valid: nothing constrains ``tech_succession``
    # against a ``predecessor_id == successor_id`` Replace row, and if one
    # exists the caller would transition the SAME asset Keep→Archived→Keep —
    # committing two bogus track_history rows and swapping the portfolio card
    # away while the asset is still Keep. Reject it at the source so no caller
    # (present or future) can treat a self row as a real successor. (codex P2)
    if predecessor_tech_id == successor_tech_id:
        return False

    from sqlalchemy import select

    from argos.models.tech_succession import RelationType, TechSuccession

    row = (
        await session.execute(
            select(TechSuccession.id).where(
                TechSuccession.predecessor_id == predecessor_tech_id,
                TechSuccession.successor_id == successor_tech_id,
                TechSuccession.relation_type == RelationType.REPLACE,
            )
        )
    ).first()
    return row is not None


async def _load_item_successors(session, tech_id: uuid.UUID):
    """The item's own successors (each carrying ``relation_type``) for the
    detail action bar's handoff-banner decision.

    ``_load_feed_card_context`` deliberately omits successors — the feed card
    ignores them — so a detail-context re-render that lands on Keep has to load
    them here, or a freshly-Kept item's handoff banner stays hidden until a
    full page reload. Only the detail action paths call this, and only for a
    Keep item, so the feed hot path never pays for the query. Reuses the detail
    service's successor loader for the exact ``GenealogyEntry`` shape the
    ``_detail_actions.html`` banner filters on.
    """
    from argos.web.services.detail import _fetch_successors

    return await _fetch_successors(session, tech_id)


def build_web_app(
    config_path: Optional[Path] = None,
    *,
    security: Optional[SecurityPolicy] = None,
) -> FastAPI:
    """Build and return the Argos FastAPI app.

    The app mounts ``/static`` from ``src/argos/web/static/`` and stores
    a configured Jinja2 templates environment on ``app.state.templates``
    so request handlers added by later issues can render views.

    ``config_path`` is the active ``config.toml`` the settings page reads and
    writes. ``_cmd_web`` passes the ``--config``-resolved path so the web UI
    edits the same file the running daemon / scheduled jobs use; when ``None``
    the settings service falls back to ``config_store.default_config_path()``.

    ``security`` is the auth/CSRF policy (ARG-195, ``argos.web.security``);
    ``None`` means "enforced, default token path", resolved per request.
    """
    app = FastAPI(
        title="Argos Web",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    # Compress HTML/CSS/JS. Neither uvicorn nor ``tailscale serve`` does, and
    # a feed page is ~55KB of repetitive markup (~9KB gzipped) — over a
    # phone link that difference is most of a navigation's wait.
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.middleware("http")
    async def _static_revalidate(request: Request, call_next):
        # Static files carried no Cache-Control, so browsers cached them
        # heuristically and a CSS change could stay invisible for a while
        # (and get copied into the service worker's precache). Always
        # revalidate; the ETag makes an unchanged file a cheap 304.
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.mount(
        "/static",
        StaticFiles(directory=_STATIC_DIR, check_dir=False),
        name="static",
    )
    app.state.templates = Jinja2Templates(directory=_TEMPLATES_DIR)
    app.state.deep_analysis_runner = DeepAnalysisRunner()

    def _domain_of(url: str | None) -> str:
        """Render-time helper: netloc of a URL, '' when unparseable."""
        if not url:
            return ""
        try:
            return urlsplit(url).netloc
        except ValueError:
            return ""

    app.state.templates.env.filters["domain"] = _domain_of

    def _domain_hue(domain: str | None) -> int:
        """Render-time helper: a stable 0–359 hue per domain for the source
        stack's monogram discs (ARG-243). Deterministic across processes —
        ``hash()`` is salted per run, so a disc would change colour on restart."""
        import zlib

        return zlib.crc32((domain or "").encode("utf-8")) % 360

    def _monogram(domain: str | None) -> str:
        """Render-time helper: the publisher's initial — ``www.theverge.com``
        → ``T``. Skips a leading ``www.``/``blog.``-style label."""
        labels = [p for p in (domain or "").lower().split(".") if p]
        for prefix in ("www", "blog", "news", "m"):
            if len(labels) > 2 and labels[0] == prefix:
                labels = labels[1:]
        return (labels[0][:1] if labels else "?").upper()

    class _AssetVersion:
        """Render-time ``asset_v``: a short hash over every CSS/JS file.

        base.html appends it as ``?v=`` to each stylesheet/script URL, so any
        change is a new URL that neither the HTTP cache nor the service
        worker's cache-first static handler can answer with the old copy. The
        hash is recomputed only when some file's mtime changes.
        """

        def __init__(self) -> None:
            self._key: tuple = ()
            self._value = "dev"

        def __str__(self) -> str:
            import hashlib

            files = sorted(
                f
                for sub in ("css", "js")
                for f in (_STATIC_DIR / sub).glob("*")
                if f.is_file()
            )
            key = tuple((f.name, f.stat().st_mtime) for f in files)
            if key != self._key:
                digest = hashlib.sha256()
                for f in files:
                    digest.update(f.read_bytes())
                self._key, self._value = key, digest.hexdigest()[:10]
            return self._value

    app.state.templates.env.globals["asset_v"] = _AssetVersion()
    app.state.templates.env.filters["domain_hue"] = _domain_hue
    app.state.templates.env.filters["monogram"] = _monogram

    def _is_favicon(url: str | None) -> bool:
        """Render-time helper: True when a cover URL is a bare favicon.

        Shares ``argos.crawler._og_image.is_favicon_url`` with the backfill so a
        cache-busting query string (``/favicon.ico?v=2``) still gets the
        favicon-chip branch instead of being stretched as a full cover image.

        The import stays lazy on purpose: ``from argos.crawler._og_image import
        …`` executes ``argos.crawler.__init__``, which transitively pulls in
        ``argos.database``. Hoisting it to registration time would break the
        ``build_web_app`` import-graph isolation invariant
        (``test_build_web_app_does_not_import_argos_database``). Python's import
        cache makes the per-render cost negligible.
        """
        from argos.crawler._og_image import is_favicon_url

        return is_favicon_url(url)

    app.state.templates.env.filters["is_favicon"] = _is_favicon

    def _reltime(value) -> str:
        """Render-time helper: a compact Korean relative time for the ticker.

        Display-only; ``datetime.now`` is acceptable here (not on a code path
        that needs deterministic output for tests). Falls back to an ISO date
        for anything older than a week or unparseable.
        """
        from datetime import datetime, timezone

        if not isinstance(value, datetime):
            return ""
        when = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - when
        secs = delta.total_seconds()
        # Negative deltas (clock skew / future timestamps) fall here too.
        if secs < 60:
            return "방금"
        if secs < 3600:
            return f"{int(secs // 60)}분 전"
        if secs < 86400:
            return f"{int(secs // 3600)}시간 전"
        if secs < 604800:
            return f"{int(secs // 86400)}일 전"
        return when.strftime("%Y-%m-%d")

    app.state.templates.env.filters["reltime"] = _reltime

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    async def index() -> RedirectResponse:
        return RedirectResponse(url="/feed")

    @app.get("/manifest.webmanifest", include_in_schema=False)
    async def manifest() -> JSONResponse:
        return JSONResponse(
            {
                "name": "ARGOS — Observatory",
                "short_name": "ARGOS",
                "description": (
                    "Local-first AI technology observatory — feed, "
                    "portfolio, and signals."
                ),
                "start_url": "/feed",
                "scope": "/",
                "display": "standalone",
                "orientation": "portrait",
                "theme_color": "#0b0d12",
                "background_color": "#0b0d12",
                "lang": "ko",
                "icons": [
                    {
                        "src": "/static/img/icons/icon-192.png",
                        "sizes": "192x192",
                        "type": "image/png",
                        "purpose": "any",
                    },
                    {
                        "src": "/static/img/icons/icon-512.png",
                        "sizes": "512x512",
                        "type": "image/png",
                        "purpose": "any",
                    },
                    {
                        "src": "/static/img/icons/icon-maskable-512.png",
                        "sizes": "512x512",
                        "type": "image/png",
                        "purpose": "maskable",
                    },
                ],
            },
            media_type="application/manifest+json",
        )

    # Pre-read the SW body once at app construction so /sw.js never does
    # disk I/O on the request path (it's served on every install/update).
    # The file lives outside the /static/ mount on purpose: serving it only
    # from the root-scope route avoids a second copy at /static/sw.js that
    # would have a needlessly narrow scope.
    _sw_body = (_ASSETS_DIR / "sw.js").read_bytes()

    @app.get("/sw.js", include_in_schema=False)
    async def service_worker() -> Response:
        return Response(
            content=_sw_body,
            media_type="application/javascript",
            headers={
                "Service-Worker-Allowed": "/",
                "Cache-Control": "no-cache",
            },
        )

    async def _render_feed(
        request: Request,
        template_name: str,
        category: Optional[str],
        cursor: Optional[str],
        session,
        *,
        first_page: bool,
        include_activity: bool = False,
        sort: Optional[str] = None,
    ) -> HTMLResponse:
        normalized = _normalize_category(category)
        normalized_sort = _normalize_feed_sort(sort)
        # feed-poll.js (ARG-203) reads #feed-list[data-latest-cursor] to know
        # what to poll "newer than". Only meaningful on the genuine first page
        # — a mid-feed "더 보기" fragment or a direct cursor hit has no single
        # "latest" position to anchor polling on, so it's left unset there.
        # Review fix (ARG-213): this MUST come from a dedicated query
        # (``latest_feed_cursor``), not from the rendered page's items. Under
        # the "recommended" default sort, page 1 is ordered by feed_score, so
        # its max-``sort_at`` item can be older than the true globally-newest
        # item (which may have a low feed_score and simply not appear on page
        # 1 at all) — deriving the baseline from the page would make
        # ``count_new_since`` report a pre-existing, never-arrived item as
        # "new". This is correct for BOTH sorts: for "latest" it matches the
        # old items[0]-derived behavior exactly (the page is already
        # time-ordered), and it additionally fixes "recommended".
        #
        # Computed BEFORE fetch_feed so the baseline's snapshot is no NEWER than
        # the rendered page's: these are two independent statements under READ
        # COMMITTED, and if the crawler commits an item between them, we must not
        # let that item be BOTH absent from the page AND its own "new since"
        # baseline (which suppresses its pill forever). Ordering the baseline
        # first means a gap item instead appears on the page and is counted as
        # new — a benign, self-healing over-count rather than a silent drop.
        latest_cursor = ""
        if first_page:
            latest_cursor = await latest_feed_cursor(session, category=normalized) or ""
        try:
            page = await fetch_feed(
                session, category=normalized, cursor=cursor, sort=normalized_sort
            )
        except ValueError as exc:
            # ``cursor`` is user-controlled query state; a stale/corrupted
            # load-more URL must not 500. Translate it to a controlled 400.
            raise HTTPException(status_code=400, detail="invalid feed cursor") from exc
        # The signal ticker is full-page chrome (feed.html), never part of the
        # HTMX "더 보기" fragment — so it's only fetched for the initial render.
        activity = await fetch_activity(session) if include_activity else []
        # Featured hero (ARG-213), first page only — the HTMX "더 보기" fragment
        # (GET /feed/items) always renders first_page=False so a second hero
        # never appears mid-scroll. The magazine layout ALWAYS needs a hero:
        # ``argos.css``'s tiers are positional (``.card--featured`` = full-width
        # lead, ``nth-child(2)``/``(3)`` = 2-up), so a page with no featured
        # card collapses into a heroless 2/3-column grid. Pre-ARG-213 the first
        # card was unconditionally the hero; we keep that guarantee below.
        items = page.items
        hero_id: Optional[uuid.UUID] = None
        if first_page and items:
            if normalized_sort == "recommended":
                # Recommended: promote the highest-feed_score item (within 48h,
                # else global) to the full-width lead and re-diversify the rest.
                # ``select_hero`` returns None when NOTHING is scored yet (fresh
                # DB / ranking pass not run) — that falls through to the natural
                # top item so the layout never loses its hero.
                selected = await select_hero(session, category=normalized)
                if selected is not None:
                    pinned = pin_hero(items, selected, diversify=True)
                    if pinned is not None:
                        items = pinned
                        hero_id = selected
                    else:
                        # ``select_hero``'s global 48h pick is off page 1 (a full
                        # page of higher-scored older items outranks it), so
                        # ``pin_hero`` couldn't place it. Rather than bury the
                        # hero window and feature an old top-ranked story,
                        # recover the freshest high-scoring item on THIS page
                        # (Codex P2). Injecting the off-page hero would duplicate
                        # it on a later keyset page, so we stay within the
                        # rendered rows; None here (no recent item on the page)
                        # falls through to the natural top item below.
                        recovered = pick_onpage_hero_within_window(
                            items, now=datetime.now(timezone.utc)
                        )
                        if recovered is not None:
                            repinned = pin_hero(items, recovered, diversify=True)
                            if repinned is not None:
                                items = repinned
                                hero_id = recovered
            # Latest sort never reorders (its whole point is strict time order,
            # so pinning a high-score-but-old item to the top would break
            # chronology — Codex review), and any unpinned recommended page
            # falls here too: feature the natural top item, which under "latest"
            # is the genuinely newest story.
            if hero_id is None:
                hero_id = items[0].id
        # 기술 칩 (ARG-319): items/hero_id가 다 정해진 뒤 표시용으로만, 한 번에 조회한다.
        event_ids = [i.id for i in items if getattr(i, "kind", "item") == "event"]
        try:
            tech_chips = {
                event_id: chips[:CARD_CHIP_LIMIT]
                for event_id, chips in (await fetch_event_tech_chips(session, event_ids)).items()
            }
        except Exception:
            # 칩은 부가 표시 — 조회 실패가 피드 전체를 깨뜨리지 않게 한다.
            _log.exception("failed to fetch tech chips for feed")
            tech_chips = {}
        return request.app.state.templates.TemplateResponse(
            request,
            template_name,
            {
                "items": items,
                "next_cursor": page.next_cursor,
                "category": normalized,
                "sort": normalized_sort,
                "first_page": first_page,
                "hero_id": hero_id,
                "activity": activity,
                "latest_cursor": latest_cursor,
                "tech_chips": tech_chips,
            },
        )

    @app.get("/feed", response_class=HTMLResponse)
    async def feed(
        request: Request,
        category: Optional[str] = None,
        cursor: Optional[str] = None,
        sort: Optional[str] = None,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        # Featured hero belongs to the genuine first page only. A direct hit on
        # ``/feed?cursor=<token>`` (browser history, shared link) is a mid-feed
        # page, so its index-0 item must not be promoted to the hero slot.
        return await _render_feed(
            request, "feed.html", category, cursor, session,
            first_page=cursor is None,
            include_activity=True,
            sort=sort,
        )

    @app.get("/feed/items", response_class=HTMLResponse)
    async def feed_items(
        request: Request,
        category: Optional[str] = None,
        cursor: Optional[str] = None,
        sort: Optional[str] = None,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        return await _render_feed(
            request,
            "_feed_items.html",
            category,
            cursor,
            session,
            first_page=False,
            sort=sort,
        )

    @app.get("/feed/poll")
    async def feed_poll(
        request: Request,
        cursor: Optional[str] = None,
        category: Optional[str] = None,
        session=Depends(_get_session),
    ) -> JSONResponse:
        # ``cursor`` is declared Optional (rather than a bare required ``str``)
        # so a missing value gets the same controlled 400 as a malformed one,
        # instead of FastAPI's default 422 — the AC only specifies "invalid
        # cursor → 400", and this keeps both failure modes on one status code.
        normalized = _normalize_category(category)
        if cursor is None:
            raise HTTPException(status_code=400, detail="invalid feed cursor")
        try:
            new_count = await count_new_since(session, category=normalized, cursor=cursor)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid feed cursor") from exc
        return JSONResponse({"new_count": new_count})

    async def _load_handoff_banners(session, view):
        """Per-asset Replace-successor lookup for the portfolio card's
        handoff banner (ARG-209).

        Bounded by ``lineage_count > 0`` — the aggregate ``fetch_portfolio``
        already computes — so a Keep-only portfolio with no succession links
        at all issues zero extra queries. Keyed by ``user_asset.id`` (the
        card's DOM id), value is the first Replace successor found.
        """
        banners: dict[uuid.UUID, ReplaceSuccessor] = {}
        for asset in (*view.active, *view.quiet):
            if asset.lineage_count <= 0:
                continue
            successors = await replace_successors(session, asset.tech_id)
            if successors:
                banners[asset.id] = successors[0]
        return banners

    async def _render_portfolio(
        request: Request,
        template_name: str,
        category: Optional[str],
        sort: Optional[str],
        cursor: Optional[str],
        session,
    ) -> HTMLResponse:
        normalized_category = _normalize_category(category)
        normalized_sort = sort if sort in _VALID_SORTS else "recency"
        try:
            view = await fetch_portfolio(
                session,
                category=normalized_category,
                sort=normalized_sort,
                cursor=cursor,
            )
        except ValueError as exc:
            # ``cursor`` is user-controlled query state; a stale/corrupted
            # load-more URL must not 500. Translate it to a controlled 400.
            raise HTTPException(
                status_code=400, detail="invalid portfolio query"
            ) from exc
        handoff_banners = await _load_handoff_banners(session, view)
        return request.app.state.templates.TemplateResponse(
            request,
            template_name,
            {
                "view": view,
                "category": normalized_category,
                "sort": normalized_sort,
                "handoff_banners": handoff_banners,
            },
        )

    @app.get("/portfolio", response_class=HTMLResponse)
    async def portfolio(
        request: Request,
        category: Optional[str] = None,
        sort: Optional[str] = None,
        cursor: Optional[str] = None,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        return await _render_portfolio(
            request, "portfolio.html", category, sort, cursor, session
        )

    @app.get("/portfolio/items", response_class=HTMLResponse)
    async def portfolio_items(
        request: Request,
        category: Optional[str] = None,
        sort: Optional[str] = None,
        cursor: Optional[str] = None,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        return await _render_portfolio(
            request, "_portfolio_items.html", category, sort, cursor, session
        )

    @app.get("/portfolio/{asset_id}/timeline", response_class=HTMLResponse)
    async def portfolio_asset_timeline(
        request: Request,
        asset_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        # ``asset_id`` is user-controlled path state; a malformed UUID or an
        # asset that no longer exists must not 500 — both render the same
        # controlled 404 fragment (this endpoint is only ever hit via HTMX,
        # never as a full-page navigation).
        try:
            parsed_id = uuid.UUID(asset_id)
        except ValueError:
            return _error_fragment(request, 404, "not found")

        tech_id = await _resolve_user_asset_tech_id(session, parsed_id)
        if tech_id is None:
            return _error_fragment(request, 404, "not found")

        events = await fetch_timeline(session, tech_id, limit=5)
        return request.app.state.templates.TemplateResponse(
            request, "_timeline.html", {"events": events}
        )

    def _render_not_found(request: Request) -> HTMLResponse:
        return request.app.state.templates.TemplateResponse(
            request, "not_found.html", {}, status_code=404
        )

    def _render_error(request: Request, request_id: str) -> HTMLResponse:
        return request.app.state.templates.TemplateResponse(
            request, "error.html", {"request_id": request_id}, status_code=500
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception(request: Request, exc: Exception) -> HTMLResponse:
        # Unhandled exceptions only — HTTPException (404/400/...) is routed
        # through Starlette's separate HTTPException middleware and never
        # reaches this handler, so the themed 404 page above is unaffected.
        # The stacktrace goes to the log only; the response body carries
        # nothing but a short request id.
        request_id = uuid.uuid4().hex[:8]
        _log.exception("unhandled error [%s] on %s", request_id, request.url.path)
        return _render_error(request, request_id)

    def _detail_origin(request: Request) -> str:
        """Which list a detail page was opened from: ``"portfolio"`` or ``"feed"``.

        Read from the same-origin Referer so the item URL stays the one canonical
        ``/item/<id>`` everywhere. A direct visit, a reload without a referrer,
        or a hop from another detail page falls back to the feed.
        """
        ref = request.headers.get("referer")
        if not ref:
            return "feed"
        parsed = urlsplit(ref)
        if parsed.netloc and parsed.netloc != request.url.netloc:
            return "feed"
        if parsed.path == "/portfolio" or parsed.path.startswith("/portfolio/"):
            return "portfolio"
        return "feed"

    @app.get("/item/{item_id}", response_class=HTMLResponse)
    async def item_detail(
        request: Request,
        item_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        # ``item_id`` is user-controlled path state; a malformed UUID must not
        # 500. Translate it to the same 404 page as a real miss.
        try:
            parsed_id = uuid.UUID(item_id)
        except ValueError:
            return _render_not_found(request)

        item = await fetch_item_detail(session, parsed_id)
        if item is None:
            return _render_not_found(request)

        # ARG-207: record a Click feed_event for the recommendation-ranker
        # training data. Best-effort — a logging failure here must never break
        # the detail page itself, so it's isolated in its own try/except and
        # never re-raised.
        try:
            from argos.models.feed_event import FeedEvent, FeedEventType

            session.add(FeedEvent(event_type=FeedEventType.CLICK, tech_item_id=parsed_id))
            await session.commit()
        except Exception:
            _log.exception("failed to record Click feed_event for %s", parsed_id)

        response = request.app.state.templates.TemplateResponse(
            request, "item_detail.html", {"item": item, "back_to": _detail_origin(request)}
        )
        # The back link and the highlighted tab depend on where the reader
        # came from, so a cache must not hand one origin's page to the other.
        response.headers["Vary"] = "Referer"
        return response

    @app.get("/tech/{entity_id}", response_class=HTMLResponse)
    async def tech_detail(
        request: Request,
        entity_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """기술 페이지 (ARG-318). 다른 이름으로 들어와도 대표 이름 주소로 옮긴다."""
        try:
            parsed_id = uuid.UUID(entity_id)
        except ValueError:
            return _render_not_found(request)

        ctx = await _tech_page_context(
            request, session, parsed_id, "", _render_not_found
        )
        if isinstance(ctx, Response):
            return ctx
        return request.app.state.templates.TemplateResponse(request, "tech_detail.html", ctx)

    @app.get("/tech/{entity_id}/timeline", response_class=HTMLResponse)
    async def tech_timeline(
        request: Request,
        entity_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """타임라인 조각 (ARG-328) — 토글이 이 영역만 바꿔 끼운다."""
        try:
            parsed_id = uuid.UUID(entity_id)
        except ValueError:
            return _render_not_found(request)

        ctx = await _tech_page_context(
            request, session, parsed_id, "/timeline", _render_not_found
        )
        if isinstance(ctx, Response):
            return ctx
        return request.app.state.templates.TemplateResponse(request, "_tech_timeline.html", ctx)

    # --- 분류 신고 (ARG-346) -------------------------------------------------
    # 응답은 모두 HTML 조각이다. 실패는 200 + HX-Retarget으로 페이지를 그대로 둔 채
    # 한 줄만 띄운다 (htmx는 4xx/5xx 본문을 끼우지 않는다). 오류는 확인과 다른 자리에
    # 넣어 되돌리기 링크를 남긴다. 다시 그리기는 기술 페이지 전용이다 — 다른 화면에서
    # 되돌리는 신고 종류는 그 이슈(ARG-347~350)가 다시 그리기를 더해야 한다.

    def _flash_only(request: Request, flash: dict) -> HTMLResponse:
        response = request.app.state.templates.TemplateResponse(
            request, "_report_flash.html", {"flash": flash}
        )
        response.headers["HX-Retarget"] = (
            "#report-error" if flash.get("error") else "#report-confirm"
        )
        response.headers["HX-Reswap"] = "innerHTML"
        return response

    def _trigger_only(event: str, detail: dict) -> HTMLResponse:
        """본문 없이 이벤트만 보낸다. 헤더라 JSON은 ASCII로 이스케이프한다."""
        return HTMLResponse(
            "", headers={"HX-Trigger": json.dumps({event: detail}), "HX-Reswap": "none"}
        )

    async def _report_failed(request: Request, session, exc: Exception) -> HTMLResponse:
        message, expected = _report_failure(exc)
        if expected:
            _log.info("report refused on %s: %s", request.url.path, message)
        else:
            _log.error("report failed on %s", request.url.path, exc_info=exc)
        await _rollback_quietly(session, "report")
        return _flash_only(request, {"message": message, "error": True})

    async def _report_target(session, entity_id: str) -> uuid.UUID:
        """주소의 id를 대표 id로. 깨진 값·없는 이름은 ``ReportError``."""
        try:
            parsed_id = uuid.UUID(entity_id)
        except ValueError:
            parsed_id = None
        canonical_id = (
            await resolve_canonical_id(session, parsed_id) if parsed_id else None
        )
        if canonical_id is None:
            raise _report_error("이 기술을 찾을 수 없어요.")
        return canonical_id

    async def _redrawn_tech_page(
        request: Request, session, entity_id: Optional[uuid.UUID], flash: dict
    ) -> HTMLResponse:
        """쓰기가 끝난 뒤의 기술 페이지. 다시 그리지 못해도 저장된 것은 알린다."""
        current_url = request.headers.get("hx-current-url", "")
        similar = parse_qs(urlsplit(current_url).query).get("similar", [""])[-1]
        try:
            canonical_id = await resolve_canonical_id(session, entity_id)
            ctx = await _tech_page_context(
                request, session, canonical_id, "", _render_not_found, similar
            )
            if not isinstance(ctx, Response):
                return request.app.state.templates.TemplateResponse(
                    request, "_tech_page.html", {**ctx, "flash": flash}
                )
        except Exception:
            _log.exception("failed to redraw tech page for %s", entity_id)
            await _rollback_quietly(session, "tech page redraw")
        return _flash_only(request, flash)

    @app.get("/tech/{entity_id}/report/branch", response_class=HTMLResponse)
    async def report_branch_picker(
        request: Request,
        entity_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        try:
            canonical_id = await _report_target(session, entity_id)
            ctx = {
                "entity_id": canonical_id,
                "groups": await fetch_branch_choices(session),
                "current": await fetch_current_choice(session, canonical_id),
            }
        except Exception as exc:
            return await _report_failed(request, session, exc)
        return request.app.state.templates.TemplateResponse(
            request, "_report_branch_picker.html", ctx
        )

    @app.post("/tech/{entity_id}/report/branch", response_class=HTMLResponse)
    async def report_branch(
        request: Request,
        entity_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        try:
            canonical_id = await _report_target(session, entity_id)
            raw = request.query_params.get("branch_id", "")
            try:
                branch_id = None if raw == "none" else uuid.UUID(raw)
            except ValueError:
                raise _report_error("고를 수 없는 갈래예요.") from None
            report_id = await report_wrong_branch(session, canonical_id, branch_id)
        except Exception as exc:
            return await _report_failed(request, session, exc)
        return await _redrawn_tech_page(
            request,
            session,
            canonical_id,
            {"message": "반영했어요", "undo_url": f"/reports/{report_id}/undo"},
        )

    @app.post("/tech/{entity_id}/report/similar/{other_id}", response_class=HTMLResponse)
    async def report_similar(
        request: Request,
        entity_id: str,
        other_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """"이건 비슷하지 않아요" (ARG-347)."""
        try:
            canonical_id = await _report_target(session, entity_id)
            other = await _report_target(session, other_id)
            report_id = await report_not_similar(session, canonical_id, other)
        except Exception as exc:
            return await _report_failed(request, session, exc)
        return await _redrawn_tech_page(
            request,
            session,
            canonical_id,
            {"message": "반영했어요", "undo_url": f"/reports/{report_id}/undo"},
        )

    @app.post("/tech/{entity_id}/report/not-tech", response_class=HTMLResponse)
    async def report_not_tech(
        request: Request,
        entity_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """"이건 기술이 아니에요" (ARG-348). 페이지가 없어지므로 화면이 이전으로 돌아간다."""
        try:
            canonical_id = await _report_target(session, entity_id)
            report_id = await report_not_technology(session, canonical_id)
        except Exception as exc:
            return await _report_failed(request, session, exc)
        return _trigger_only(
            "report:leave",
            {"message": "반영했어요", "undo_url": f"/reports/{report_id}/undo"},
        )

    @app.get("/tech/{entity_id}/report/merged", response_class=HTMLResponse)
    async def report_merged_picker(
        request: Request,
        entity_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """뗄 이름 선택지 (ARG-349). 읽기만 한다."""
        try:
            canonical_id = await _report_target(session, entity_id)
            tech = await fetch_tech_page(session, canonical_id)
            if tech is None:
                raise _report_error("이 기술은 신고할 수 없어요.")
        except Exception as exc:
            return await _report_failed(request, session, exc)
        return request.app.state.templates.TemplateResponse(
            request, "_report_alias_picker.html", {"tech": tech}
        )

    @app.post("/tech/{entity_id}/report/merged", response_class=HTMLResponse)
    async def report_merged(
        request: Request,
        entity_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """"다른 기술이 하나로 합쳐졌어요" (ARG-349). ``alias_id`` 없으면 기록만."""
        try:
            canonical_id = await _report_target(session, entity_id)
            raw = request.query_params.get("alias_id")
            try:
                alias_id = None if raw is None else uuid.UUID(raw)
            except ValueError:
                raise _report_error("뗄 수 없는 이름이에요.") from None
            report_id = await report_wrongly_merged(session, canonical_id, alias_id)
        except Exception as exc:
            return await _report_failed(request, session, exc)
        message = (
            "기록했어요"
            if alias_id is None
            else "반영했어요. 페이지는 다음 밤 처리 뒤에 생깁니다"
        )
        return await _redrawn_tech_page(
            request,
            session,
            canonical_id,
            {"message": message, "undo_url": f"/reports/{report_id}/undo"},
        )

    @app.post("/event/{event_id}/report/mixed", response_class=HTMLResponse)
    async def report_mixed(
        request: Request,
        event_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        try:
            try:
                parsed_id = uuid.UUID(event_id)
            except ValueError:
                raise _report_error("이 사건을 찾을 수 없어요.") from None
            report_id = await report_mixed_event(session, parsed_id)
        except Exception as exc:
            return await _report_failed(request, session, exc)
        return _flash_only(
            request,
            {
                "message": "기록했어요",
                "undo_url": f"/reports/{report_id}/undo",
                "undo_target": "#report-confirm",
            },
        )

    @app.post("/reports/{report_id}/undo", response_class=HTMLResponse)
    async def report_undo(
        request: Request,
        report_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        try:
            try:
                parsed_id = uuid.UUID(report_id)
            except ValueError:
                raise _report_error("신고를 찾을 수 없어요.") from None
            report = await undo_report(session, parsed_id)
        except Exception as exc:
            return await _report_failed(request, session, exc)
        # 사건 신고는 다시 그릴 것이 없다 — 확인 자리의 한 줄만 바꾼다.
        if getattr(report, "kind", None) == "MixedEvent":
            return _flash_only(request, {"message": "되돌렸어요"})
        # "기술 아님"은 다른 화면에서 되돌린다 — 그 화면이 스스로 새로 읽는다.
        # (ReportKind는 str enum. 웹 import 그래프를 늘리지 않으려고 값으로 비교한다.)
        if getattr(report, "kind", None) == "NotTechnology":
            return _trigger_only("report:undone", {"message": "되돌렸어요"})
        # 쌍 신고는 반대쪽 페이지에서도 되돌릴 수 있다 — 보고 있는 쪽을 다시 그린다.
        entity_id, other_id = report.entity_id, report.other_entity_id
        current_path = urlsplit(request.headers.get("hx-current-url", "")).path
        if other_id is not None and current_path.startswith("/tech/"):
            try:
                # 양쪽 다 지금의 대표로 접어 비교한다(저장한 id가 그 사이 별칭이 됐을 수 있다).
                page_id = uuid.UUID(current_path.removeprefix("/tech/"))
                shown = await resolve_canonical_id(session, page_id)
                if shown == await resolve_canonical_id(session, other_id):
                    entity_id = other_id
            except Exception:
                _log.exception("failed to match %s to report %s", current_path, parsed_id)
                await _rollback_quietly(session, "report page match")
        return await _redrawn_tech_page(request, session, entity_id, {"message": "되돌렸어요"})

    @app.get("/branch/{branch_id}", response_class=HTMLResponse)
    async def branch_detail(
        request: Request,
        branch_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """갈래 페이지 (ARG-320). 없는 갈래·잘못된 주소는 '없음' 화면."""
        try:
            parsed_id = uuid.UUID(branch_id)
        except ValueError:
            return _render_not_found(request)
        branch_page = await fetch_branch_page(session, parsed_id)
        if branch_page is None:
            return _render_not_found(request)
        return request.app.state.templates.TemplateResponse(
            request, "branch_detail.html", {"branch_page": branch_page}
        )

    @app.get("/event/{event_id}", response_class=HTMLResponse)
    async def event_detail(
        request: Request,
        event_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """사건 상세 (ARG-243) — the event card's destination.

        Every lookup goes through ``resolve_event()`` first: an event that was
        later merged away keeps its row as a tombstone pointing at the
        survivor, so yesterday's link redirects to where its content lives now
        instead of 404ing. This is the only path that keeps old links alive.
        """
        try:
            parsed_id = uuid.UUID(event_id)
        except ValueError:
            return _render_not_found(request)

        resolved_id = await resolve_event(session, parsed_id)
        if resolved_id != parsed_id:
            return RedirectResponse(url=f"/event/{resolved_id}", status_code=307)

        event = await fetch_event_detail(session, parsed_id)
        if event is None:
            return _render_not_found(request)

        # 기술 칩(ARG-319): Click 기록 commit보다 먼저 조회한다 — commit이 실패해도
        # 세션이 롤백 필요 상태가 되기 전에 읽는다. 칩 실패는 상세를 깨뜨리지 않는다.
        try:
            chips_by_event = await fetch_event_tech_chips(session, [parsed_id])
        except Exception:
            _log.exception("failed to fetch tech chips for event %s", parsed_id)
            chips_by_event = {}
            # 실패한 조회가 트랜잭션을 망가뜨려 아래 Click 기록까지 잃지 않게 한다.
            await _rollback_quietly(session, "tech chips")

        # 비슷한 기술의 최근 소식(ARG-329): rep_item 로드 전에 — rollback은 ORM
        # 객체를 만료시킨다. 칩 조회가 실패했으면 부르지 않는다.
        tech_chips = chips_by_event.get(parsed_id, [])
        similar_news: tuple[SimilarNews, ...] = ()
        if tech_chips:
            similar_news = await _similar_news_or_empty(
                session, parsed_id, [c.entity_id for c in tech_chips]
            )

        # Keep/Pass act on the representative document (decision 1), so the
        # action bar renders from its feed-card context like the item page.
        rep_item = None
        if event.rep_id is not None:
            rep_item = await _load_feed_card_context(session, event.rep_id)
            if rep_item is not None and getattr(rep_item["status"], "value", None) == "Keep":
                rep_item["successors"] = await _load_item_successors(session, event.rep_id)

            # Click → the representative document until feed_events gains an
            # event column (needs a migration — a separate, human-owned task).
            try:
                from argos.models.feed_event import FeedEvent, FeedEventType

                session.add(
                    FeedEvent(event_type=FeedEventType.CLICK, tech_item_id=event.rep_id)
                )
                await session.commit()
            except Exception:
                _log.exception("failed to record Click feed_event for event %s", parsed_id)
                try:
                    await session.rollback()
                except Exception:
                    _log.exception("rollback after Click feed_event failure also failed")

        # 심층 분석 영역(ARG-336): 실패해도 나머지 상세는 그대로 보인다.
        deep_analysis = None
        try:
            deep_analysis = await _load_deep_analysis(
                request, session, parsed_id, [d.id for d in event.documents]
            )
        except Exception:
            _log.exception("failed to load deep analysis for event %s", parsed_id)
            await _rollback_quietly(session, "deep analysis")

        from types import SimpleNamespace

        return request.app.state.templates.TemplateResponse(
            request,
            "event_detail.html",
            {
                "event": event,
                "deep_analysis": deep_analysis,
                "item": SimpleNamespace(**rep_item) if rep_item else None,
                "action_context": "event",
                "tech_chips": tech_chips,
                "similar_news": similar_news,
            },
        )

    async def _load_deep_analysis(request: Request, session, event_id, doc_ids):
        """뷰를 읽되, 대기·진행 중인데 이 웹에서 돌고 있지 않은 행은 '중단됨'으로 정리한다.

        시작 정리가 실패(launchd가 DB보다 먼저 웹을 띄움 등)하거나 건너뛰어도 사건이
        "분석 중…"에 영원히 묶여 다시 누를 수 없게 되지 않도록 하는 자가 치유다.
        """
        view = await load_deep_analysis_view(session, event_id, doc_ids)
        runner = request.app.state.deep_analysis_runner
        if view is not None and view.in_progress and not runner.is_running(event_id):
            await mark_interrupted(session, event_id)
            view = await load_deep_analysis_view(session, event_id, doc_ids)
        return view

    async def _deep_analysis_partial(
        request: Request, session, event_id: str, *, start: bool
    ) -> HTMLResponse:
        """심층 분석 영역 부분 응답. ``start``면 접수(claim)하고 실행기를 띄운다."""
        try:
            parsed_id = uuid.UUID(event_id)
        except ValueError:
            return _render_not_found(request)
        survivor_id = await resolve_event(session, parsed_id)
        event = await fetch_event_detail(session, survivor_id)
        if event is None:
            return _render_not_found(request)
        doc_ids = [d.id for d in event.documents]
        if start and doc_ids:
            status = (
                DeepAnalysisStatus.WAITING if turn_is_held() else DeepAnalysisStatus.RUNNING
            )
            if await claim_deep_analysis(session, survivor_id, status=status):
                request.app.state.deep_analysis_runner.start(survivor_id)
        view = await _load_deep_analysis(request, session, survivor_id, doc_ids)
        return request.app.state.templates.TemplateResponse(
            request, "_event_deep_analysis.html", {"deep_analysis": view}
        )

    @app.post("/event/{event_id}/deep-analysis", response_class=HTMLResponse)
    async def event_deep_analysis_start(
        request: Request,
        event_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """심층 분석 시작 (ARG-336). 진행 중이면 새로 시작하지 않고 진행 상태만 돌려준다."""
        return await _deep_analysis_partial(request, session, event_id, start=True)

    @app.get("/event/{event_id}/deep-analysis", response_class=HTMLResponse)
    async def event_deep_analysis_status(
        request: Request,
        event_id: str,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """심층 분석 영역의 현재 상태 (3초 폴링 대상)."""
        return await _deep_analysis_partial(request, session, event_id, start=False)

    @app.post("/events/batch")
    async def events_batch(
        request: Request,
        session=Depends(_get_session),
    ) -> JSONResponse:
        """Batch-insert front-end feed_events (Impression/Click/Dwell, ARG-207).

        Body: ``{"events": [{"type": "Impression", "item_id": "<uuid>", "value":
        <float, optional>}, ...]}``. Unknown ``type`` values, malformed
        ``item_id`` values, and ``item_id``s that don't reference an existing
        tech_item are silently skipped (not counted in ``inserted``) — this
        endpoint is fed by a beacon/fetch from the browser, so it must never 500
        on a malformed or adversarial payload.

        The dangling-``item_id`` skip is what keeps the batch *all-or-nothing*
        from silently dropping good events: the client (feed-events.js) clears
        its queue before sending and never retries, so if one FK-violating id
        rolled the whole commit back, every co-batched Impression/Dwell/Click
        would be lost. Filtering to existing ids up front keeps the good events.
        """
        from argos.models.feed_event import FeedEvent, FeedEventType
        from argos.models.tech_item import TechItem
        from sqlalchemy import select

        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"inserted": 0})

        events = body.get("events") if isinstance(body, dict) else None
        if not isinstance(events, list):
            return JSONResponse({"inserted": 0})

        # Parse + validate first, collecting well-formed candidates. item_id
        # existence is checked in one query below rather than trusting the FK
        # to fail the (shared) commit for the whole batch.
        candidates: list[tuple[FeedEventType, uuid.UUID, Optional[float]]] = []
        for raw in events:
            if not isinstance(raw, dict):
                continue
            try:
                event_type = FeedEventType(raw.get("type"))
                item_id = uuid.UUID(str(raw.get("item_id")))
            except (ValueError, TypeError, AttributeError):
                continue

            value = raw.get("value")
            try:
                value = float(value) if value is not None else None
            except (TypeError, ValueError):
                value = None

            candidates.append((event_type, item_id, value))

        if not candidates:
            return JSONResponse({"inserted": 0})

        inserted = 0
        try:
            wanted = {item_id for _, item_id, _ in candidates}
            existing = set(
                (
                    await session.execute(
                        select(TechItem.id).where(TechItem.id.in_(wanted))
                    )
                )
                .scalars()
                .all()
            )
            for event_type, item_id, value in candidates:
                if item_id not in existing:
                    continue  # dangling id — skip, don't sink the batch
                session.add(
                    FeedEvent(event_type=event_type, tech_item_id=item_id, value=value)
                )
                inserted += 1

            if inserted:
                await session.commit()
        except Exception:
            _log.exception("failed to insert feed_events batch")
            return JSONResponse({"inserted": 0})

        return JSONResponse({"inserted": inserted})

    def _error_fragment(request: Request, status_code: int, message: str) -> HTMLResponse:
        return HTMLResponse(
            f'<div class="action-error" data-status="{status_code}">{message}</div>',
            status_code=status_code,
        )

    def _action_response(
        request: Request,
        item: dict,
        partial_name: str,
        *,
        is_featured: bool = False,
    ) -> HTMLResponse:
        from types import SimpleNamespace

        return request.app.state.templates.TemplateResponse(
            request,
            partial_name,
            {"item": SimpleNamespace(**item), "is_featured": is_featured},
        )

    async def _detail_action_response(
        request: Request,
        session,
        item: dict,
        tech_id: uuid.UUID,
        *,
        action_context: str = "detail",
    ) -> HTMLResponse:
        """Detail-page action response: the standalone action bar PLUS an
        out-of-band refresh of the 관련 신호 section.

        The action bar renders from the feed-card ``item`` dict (as before); the
        signals section needs the full ``ItemDetailView`` because this PR made
        its layout depend on ``item.status`` (Keep → unified timeline). Reloading
        it here keeps it consistent with the just-changed status instead of going
        stale until a full reload (codex P2). ``fetch_item_detail`` reflects the
        already-committed new state; ``None`` (item vanished) simply omits the
        out-of-band block.

        A Keep item's action bar shows the ARG-209 handoff banner, which filters
        on ``item["successors"]`` — but ``_load_feed_card_context`` omits that
        key. EVERY detail-context mutation routes its action bar through here, so
        load the successors here (only for a Keep item; a non-Keep bar never
        reads them) rather than in each caller. Otherwise a caller that lands on
        Keep without pre-loading successors — e.g. untrack's stale-``user_asset_id``
        fallback rendering a since-re-Kept tech — would silently drop the banner
        (Jinja treats the missing key as falsy, no error) until a full reload
        (codex P2).
        """
        from types import SimpleNamespace

        if (
            item.get("successors") is None
            and getattr(item.get("status"), "value", None) == "Keep"
        ):
            item["successors"] = await _load_item_successors(session, tech_id)

        # The event page (ARG-243) has no 관련 신호 section to refresh.
        signals_item = (
            await fetch_item_detail(session, tech_id)
            if action_context == "detail"
            else None
        )
        return request.app.state.templates.TemplateResponse(
            request,
            "_detail_actions_oob.html",
            {
                "item": SimpleNamespace(**item),
                "signals_item": signals_item,
                "action_context": action_context,
            },
        )

    async def _toggle_item(
        request: Request,
        item_id: str,
        target_status,
        session,
        *,
        is_featured: bool,
        currently_active: bool = False,
        partial_name: str = "_feed_card.html",
        context: str = "feed",
        entry: Optional[str] = None,
    ) -> HTMLResponse:
        try:
            parsed_id = uuid.UUID(item_id)
        except ValueError:
            return _error_fragment(request, 404, "not found")
        parsed_entry: Optional[uuid.UUID] = None
        if entry is not None:
            try:
                parsed_entry = uuid.UUID(entry)
            except ValueError:
                return _error_fragment(request, 404, "not found")

        item = await _load_feed_card_context(session, parsed_id)
        if item is None:
            return _error_fragment(request, 404, "not found")

        # Toggle semantics: ``currently_active`` is the state the *client* drew
        # (the button showed ✓). Deriving set-vs-clear from what the user saw —
        # not the live DB row — keeps a stale service-worker-cached card from
        # inverting the action (see toggle_asset docstring).
        await toggle_asset(
            session, parsed_id, target_status, currently_active=currently_active
        )

        # ``_get_session`` only opens and closes the AsyncSession; it does not
        # auto-commit. Without this explicit commit the change is rolled back
        # when the request dependency closes, so a reload would still see the
        # old status.
        await session.commit()

        # Reload so the re-rendered card reflects the fresh status (or its
        # absence, after a toggle-off). A None here means the TechItem row was
        # deleted between the guard above and this reload — return the 404
        # fragment rather than let SimpleNamespace(**None) raise a 500.
        item = await _load_feed_card_context(session, parsed_id)
        if item is None:
            return _error_fragment(request, 404, "not found")
        # A detail-page mutation re-renders the standalone action bar (+ an OOB
        # signals refresh). _detail_action_response loads the handoff-banner
        # successors itself when the item is Keep, so every detail-context caller
        # gets a correct bar without each pre-loading them.
        if partial_name == "_detail_actions.html":
            return await _detail_action_response(
                request, session, item, parsed_id, action_context=context
            )
        # An event card (ARG-243) acted on its representative document; it
        # re-renders as the same event card, not as that document's own card.
        if parsed_entry is not None:
            entry_item = await fetch_feed_entry(session, parsed_entry)
            if entry_item is not None:
                return request.app.state.templates.TemplateResponse(
                    request,
                    "_feed_card.html",
                    {"item": entry_item, "is_featured": is_featured},
                )
        return _action_response(
            request, item, partial_name, is_featured=is_featured
        )

    # ``context=detail`` (ARG-184) tells keep/pass/untrack to re-render the
    # item-detail page's standalone action bar (``_detail_actions.html``)
    # instead of a feed-card fragment. It is opt-in via a query param so the
    # feed's existing hx-post calls (which never send it) are byte-for-byte
    # unaffected — the default keeps returning ``_feed_card.html``.
    def _partial_for(context: str) -> str:
        return (
            "_detail_actions.html"
            if context in _DETAIL_CONTEXTS
            else "_feed_card.html"
        )

    @app.post("/items/{item_id}/keep", response_class=HTMLResponse)
    async def keep_item(
        request: Request,
        item_id: str,
        featured: bool = False,
        active: bool = False,
        context: str = "feed",
        entry: Optional[str] = None,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        from argos.models.user_asset import AssetStatus

        return await _toggle_item(
            request,
            item_id,
            AssetStatus.KEEP,
            session,
            is_featured=featured,
            currently_active=active,
            partial_name=_partial_for(context),
            context=context,
            entry=entry,
        )

    @app.post("/items/{item_id}/pass", response_class=HTMLResponse)
    async def pass_item(
        request: Request,
        item_id: str,
        featured: bool = False,
        active: bool = False,
        context: str = "feed",
        entry: Optional[str] = None,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        from argos.models.user_asset import AssetStatus

        return await _toggle_item(
            request,
            item_id,
            AssetStatus.ARCHIVED,
            session,
            is_featured=featured,
            currently_active=active,
            partial_name=_partial_for(context),
            context=context,
            entry=entry,
        )

    @app.post("/assets/{user_asset_id}/untrack", response_class=HTMLResponse)
    async def untrack_asset(
        request: Request,
        user_asset_id: str,
        context: str = "feed",
        tech_id: Optional[str] = None,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        from argos.models.user_asset import AssetStatus
        from argos.services.asset_transition import TransitionOutcome

        try:
            parsed_id = uuid.UUID(user_asset_id)
        except ValueError:
            return _error_fragment(request, 404, "not found")

        resolved_tech_id = await _resolve_user_asset_tech_id(session, parsed_id)
        if resolved_tech_id is not None:
            outcome = await transition_asset(
                session, resolved_tech_id, AssetStatus.ARCHIVED
            )
            if outcome is not TransitionOutcome.NOOP:
                # Both a real Keep→Archived transition (TRANSITIONED) and a
                # freshly-inserted Archived row (CREATED — the UserAsset was
                # concurrently cleared between resolve and here) mutate state and
                # must be persisted; the request session does not auto-commit
                # (see keep/pass above). Only NOOP (already Archived) changed
                # nothing, so it needs no commit.
                await session.commit()

        if context in _DETAIL_CONTEXTS:
            # The detail page has exactly one card on screen, so untracking
            # can't just delete it like the portfolio does — it re-renders the
            # action bar in place instead (ARG-184). ``tech_id`` is threaded
            # through as a query param because a stale/already-cleared
            # ``user_asset_id`` cannot be resolved back to it after the fact.
            detail_tech_id = resolved_tech_id
            if detail_tech_id is None and tech_id is not None:
                try:
                    detail_tech_id = uuid.UUID(tech_id)
                except ValueError:
                    return _error_fragment(request, 404, "not found")
            if detail_tech_id is None:
                return _error_fragment(request, 404, "not found")
            item = await _load_feed_card_context(session, detail_tech_id)
            if item is None:
                return _error_fragment(request, 404, "not found")
            return await _detail_action_response(
                request, session, item, detail_tech_id, action_context=context
            )

        # Untracking archives the asset, dropping it out of the Keep-only
        # portfolio. A missing row (a stale cached /portfolio card whose asset
        # was already cleared — e.g. a feed toggle-off deleted the UserAsset) or
        # an already-Archived row both mean the desired end state already holds.
        # Return an empty body so the HTMX ``outerHTML`` swap removes the card,
        # idempotently — a 404/409 error fragment would leave a stale, dead card
        # displaying an error even though the untrack goal is satisfied.
        return HTMLResponse("", status_code=200)

    @app.post("/assets/{user_asset_id}/handoff", response_class=HTMLResponse)
    async def handoff_asset(
        request: Request,
        user_asset_id: str,
        successor_tech_id: Optional[str] = None,
        context: Optional[str] = None,
        session=Depends(_get_session),
    ) -> HTMLResponse:
        """Succession handoff (ARG-209): archive the predecessor asset (named
        by ``user_asset_id``), Keep the successor (``successor_tech_id``).

        Both transitions reuse ``transition_asset`` — each independently
        upserted/logged to ``track_history`` — so the action is idempotent by
        construction: replaying it is two NOOPs. If the successor is already
        Keep (the "이미 tracking 중" case), only the predecessor's archive has
        any effect; the successor's transition_asset call still runs but
        NOOPs.

        The successor is verified to be a real ``Replace`` successor of the
        predecessor before anything transitions, so a modified or stale
        ``successor_tech_id`` cannot hand the asset off to an unrelated tech
        item and corrupt the portfolio.

        Response by ``context``: ``detail`` re-renders the whole detail action
        area (``_detail_actions.html``) — the predecessor is now Archived, so
        the banner drops and the bar reflects the new state in place (the
        button targets ``#detail-actions-<id>``). Otherwise an empty 200 body
        mirrors ``untrack``'s portfolio contract: the caller's hx-swap removes
        the whole predecessor card.
        """
        from argos.models.user_asset import AssetStatus

        try:
            parsed_asset_id = uuid.UUID(user_asset_id)
        except ValueError:
            return _error_fragment(request, 404, "not found")

        if successor_tech_id is None:
            return _error_fragment(request, 404, "not found")
        try:
            parsed_successor_id = uuid.UUID(successor_tech_id)
        except ValueError:
            return _error_fragment(request, 404, "not found")

        predecessor_tech_id = await _resolve_user_asset_tech_id(
            session, parsed_asset_id
        )
        if predecessor_tech_id is None:
            return _error_fragment(request, 404, "not found")

        # Predecessor liveness is decided by the locked transition outcomes below,
        # NOT by a separate unlocked status read here. An earlier read-then-
        # transition guard rejected any non-Keep predecessor up front, but that
        # read couldn't tell a raced/crafted revival apart from a harmless
        # completed-handoff *replay* (predecessor already Archived, successor
        # already Keep): it 409'd the replay before the both-NOOP outcome branch
        # could recognize it, replacing a detail target with an error fragment on
        # a mere double-submit (codex P2). The FOR-UPDATE-locked outcome gate is
        # the single authoritative serialization point, so the up-front read is
        # gone. See the gate below for exactly what it does and does not enforce.

        # Reject a handoff whose successor is not an actual Replace successor of
        # this predecessor (stale banner after the lineage changed, or a
        # hand-crafted POST). Without this a single request could archive the
        # asset and Keep an arbitrary/self UUID, corrupting the portfolio.
        if not await _is_replace_successor(
            session, predecessor_tech_id, parsed_successor_id
        ):
            return _error_fragment(request, 409, "invalid successor")

        # transition_asset locks each row FOR UPDATE, so its outcome is the sole
        # authoritative serialization point for the predecessor's live-Keep state.
        # Revival guard (codex P2): reject ONLY when the predecessor was NOT
        # archived-from-live by this request (NOOP = already Archived, CREATED =
        # row gone) *and* the successor would be NEWLY promoted to Keep — that
        # combination revives a dismissed asset from a stale/crafted/raced POST.
        # A completed-handoff replay (both NOOP — successor already Keep) is
        # harmless and still 200. Returning before commit discards the pending
        # successor Keep (the session rolls back on close), like the other
        # early-return guards.
        from argos.services.asset_transition import TransitionOutcome

        archived = await transition_asset(
            session, predecessor_tech_id, AssetStatus.ARCHIVED
        )
        kept = await transition_asset(session, parsed_successor_id, AssetStatus.KEEP)
        # Commit ONLY the two safe outcome shapes; reject (before commit, so the
        # pending writes roll back) everything else. transition_asset locks the
        # row FOR UPDATE, so these outcomes are authoritative.
        #   - legit handoff: the predecessor was archived FROM LIVE by this
        #     request (TRANSITIONED). CREATED would mean the row was deleted and
        #     we'd resurrect it as Archived; NOOP that it was already Archived —
        #     neither is a real handoff.
        #   - benign replay: predecessor already Archived AND successor already
        #     Keep (both NOOP) — a completed handoff replayed; no writes happen.
        # Any other mix (NOOP/CREATED archive with a NEW successor Keep, or a
        # CREATED archive that recreates a cleared predecessor) is a stale/
        # crafted/raced revival and must not persist. (codex P2)
        #
        # NOTE: TRANSITIONED is agnostic to the *prior* status — any non-Archived
        # predecessor → Archived qualifies, not strictly Keep→Archived. That is
        # deliberate, not an oversight: a handoff is only ever offered from a Keep
        # asset (the portfolio lists Keep only; the detail banner renders only
        # when is_kept), and no code path writes AssetStatus.TRACKING to a
        # user_asset, so a live predecessor reaching here is always Keep. A
        # hypothetical Tracking predecessor would archive+promote to a fully
        # consistent state (no revival, no DB/UI divergence) — so gating on the
        # prior status here would only re-introduce the unlocked-read/replay
        # fragility removed above, guarding a state nothing can produce.
        legit_handoff = archived == TransitionOutcome.TRANSITIONED
        benign_replay = (
            archived == TransitionOutcome.NOOP and kept == TransitionOutcome.NOOP
        )
        if not (legit_handoff or benign_replay):
            return _error_fragment(request, 409, "asset not kept")
        await session.commit()

        if context in _DETAIL_CONTEXTS:
            # Re-render the predecessor's detail action area, now Archived: the
            # handoff banner is gone and the bar shows Keep/Pass instead of a
            # stale Untrack for a state that no longer exists.
            item = await _load_feed_card_context(session, predecessor_tech_id)
            if item is None:
                return _error_fragment(request, 404, "not found")
            return await _detail_action_response(
                request, session, item, predecessor_tech_id, action_context=context
            )

        return HTMLResponse("", status_code=200)

    # ---- Settings (ARG-186) ------------------------------------------------
    # No DB session: settings read/write only ``config.toml`` via config_store.
    @app.get("/settings", response_class=HTMLResponse)
    async def settings(request: Request) -> HTMLResponse:
        saved = request.query_params.get("saved") == "1"
        view = load_settings_view(config_path, saved=saved)
        return request.app.state.templates.TemplateResponse(
            request, "settings.html", {"view": view}
        )

    @app.post("/settings")
    async def save_settings(request: Request) -> Response:
        form = await request.form()
        updates: dict[str, str] = {}
        for spec in EDITABLE_FIELDS:
            if spec.kind == "bool":
                # A checkbox posts its value only when checked, so absence alone
                # is ambiguous: an intentional uncheck vs. a partial POST that
                # never carried the field. The template emits a hidden
                # ``<key>__present`` marker next to every checkbox, so we only
                # treat absence as an uncheck when that marker proves the field
                # was actually on this form. A partial/non-browser POST that
                # omits the marker leaves the bool untouched.
                if f"{spec.key}__present" in form:
                    updates[spec.key] = "true" if spec.key in form else "false"
            elif spec.kind == "weekdays":
                # A toggle-button group posts one entry per checked day (and
                # nothing when all are off). Like the bool checkbox it carries a
                # hidden ``<key>__present`` marker so an all-off submission is a
                # real (validation-rejected) empty list, not a partial POST.
                if f"{spec.key}__present" in form:
                    updates[spec.key] = ",".join(form.getlist(spec.key))
            elif spec.key in form:
                # Only update non-bool fields the form actually carried. The full
                # settings form submits every input (empty strings included), so
                # this is a no-op for a real browser but keeps a partial POST from
                # blanking untouched fields (e.g. briefing.weekdays min_length=1).
                updates[spec.key] = str(form[spec.key])

        errors = apply_settings(updates, config_path)
        if errors:
            # Post-Redirect-Get is skipped on failure: re-render in place so the
            # user keeps their typed values and sees inline field errors.
            view = load_settings_view(config_path, submitted=updates, errors=errors)
            return request.app.state.templates.TemplateResponse(
                request, "settings.html", {"view": view}, status_code=400
            )
        # PRG: redirect so a refresh doesn't re-POST the form.
        return RedirectResponse("/settings?saved=1", status_code=303)

    # ---- Morning briefing push (ARG-321) -----------------------------------
    # The settings page's push-settings.js subscribes this browser with the
    # VAPID public key and registers the subscription here. Endpoints travel
    # in POST bodies only — they are capability URLs and must not end up in
    # access logs or history.
    _vapid_cache: dict = {}

    def _vapid():
        from argos.web.push import default_key_path, load_or_create_vapid

        # Keyed by path + mtime (like the web token): a rotated or deleted
        # key file must not leave /push/key handing out a public key that no
        # longer matches what `argos brief` signs with.
        path = default_key_path()

        def _stamp():
            try:
                return path.stat().st_mtime_ns
            except FileNotFoundError:
                return None

        cached = _vapid_cache.get("key")
        if cached is None or cached[0] != (path, _stamp()):
            vapid = load_or_create_vapid(path)  # recreates a deleted file
            cached = ((path, _stamp()), vapid)
            _vapid_cache["key"] = cached
        return cached[1]

    async def _push_body(request: Request) -> dict:
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid json") from None
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="invalid body")
        return body

    def _push_endpoint(body: dict) -> str:
        endpoint = body.get("endpoint")
        if (
            not isinstance(endpoint, str)
            or not endpoint.startswith("https://")
            or len(endpoint) > 2048
        ):
            raise HTTPException(status_code=400, detail="invalid endpoint")
        return endpoint

    @app.get("/push/key")
    async def push_key() -> JSONResponse:
        from argos.web.push import public_key_b64

        return JSONResponse(
            {"publicKey": public_key_b64(_vapid())},
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/push/subscribe")
    async def push_subscribe(
        request: Request, session=Depends(_get_session)
    ) -> JSONResponse:
        from argos.web.push import device_label, subject_origin
        from argos.web.services.push_briefing import upsert_subscription

        body = await _push_body(request)
        endpoint = _push_endpoint(body)
        keys = body.get("keys")
        if not isinstance(keys, dict):
            raise HTTPException(status_code=400, detail="invalid keys")
        p256dh, auth_key = keys.get("p256dh"), keys.get("auth")
        if not all(isinstance(k, str) and 0 < len(k) <= 255 for k in (p256dh, auth_key)):
            raise HTTPException(status_code=400, detail="invalid keys")
        label = device_label(request.headers.get("user-agent"))
        forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
        forwarded_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
        origin = subject_origin(
            forwarded_proto or request.url.scheme,
            forwarded_host or request.headers.get("host"),
        )
        await upsert_subscription(
            session,
            endpoint=endpoint,
            p256dh=p256dh,
            auth=auth_key,
            label=label,
            origin=origin,
        )
        return JSONResponse({"subscribed": True, "label": label})

    @app.post("/push/unsubscribe")
    async def push_unsubscribe(
        request: Request, session=Depends(_get_session)
    ) -> JSONResponse:
        from argos.web.services.push_briefing import remove_subscription

        endpoint = _push_endpoint(await _push_body(request))
        await remove_subscription(session, endpoint=endpoint)
        return JSONResponse({"subscribed": False})

    @app.post("/push/status")
    async def push_status(
        request: Request, session=Depends(_get_session)
    ) -> JSONResponse:
        from argos.web.services.push_briefing import has_subscription

        endpoint = _push_endpoint(await _push_body(request))
        return JSONResponse(
            {"subscribed": await has_subscription(session, endpoint=endpoint)}
        )

    # Last, so the auth/CSRF gate is the outermost middleware (ARG-195).
    install_security(app, security)
    return app
