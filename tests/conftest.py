"""테스트 공통 fixture 정의.

ARG-191: DB 테스트 격리
-----------------------
DB-backed 테스트는 개발자의 실제 dev DB(``settings.database_url`` → 기본
``argos`` DB)가 아니라 같은 Postgres 서버 위의 별도 스크래치 DB(기본
``argos_test``)만 사용해야 한다. 이를 강제하기 위해:

1. 이 파일의 최상단(다른 어떤 ``argos.*`` 모듈보다 먼저 실행됨)에서
   ``POSTGRES_DB`` 환경변수를 스크래치 DB 이름으로 덮어쓴다. pytest는 실제
   테스트 모듈을 임포트하기 전에 conftest.py들을 먼저 로드하므로, 이후
   ``argos.config.settings``(그리고 각 테스트 파일이 import 시점에 캡처하는
   ``settings.database_url``)는 항상 스크래치 DB를 가리키게 된다.
2. 세션 스코프 autouse fixture가 (Postgres 서버가 열려 있을 때만) 스크래치
   DB를 DROP/CREATE로 매 세션 초기화하고, pgvector/uuid-ossp 익스텐션을 켠
   뒤 ORM 모델 메타데이터로 스키마를 만든다. 서버 자체가 열려 있지 않으면
   (릴리즈 CI처럼 Postgres가 없는 환경) 아무 것도 하지 않고 조용히 넘어가서
   각 DB 테스트 파일의 기존 ``skipif`` self-skip 메커니즘이 정상 동작한다.

dev DB에는 이 conftest에서 절대 쓰기(CREATE/DROP/INSERT/...)를 하지 않는다 —
건드리는 것은 오직 ``POSTGRES_DB``로 지정된 스크래치 DB 뿐이다.

3. 위 (1)에서 ``POSTGRES_DB``를 덮어쓰기 **직전**, 실제 dev DB명(env var →
   .env 파일 → 하드코드 기본값 ``argos`` 순)을 별도로 읽어 스크래치 DB명과
   비교한다. 둘이 같으면(예: 개발자 셸에 ``ARGOS_TEST_DB_NAME=argos``가 export
   돼 있는 경우) pytest 컬렉션 단계에서 즉시 ``RuntimeError``로 중단한다 —
   그렇지 않으면 (2)의 세션 fixture가 dev DB를 DROP해 버린다.
"""

from __future__ import annotations

import builtins
import functools
import os
import socket
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

# --------------------------------------------------------------------- #
# Isolated scratch DB name — must be set before `argos.config` is ever
# imported (by us or by any test module) since `Settings()`/`Secrets()` are
# module-level singletons resolved once at import time.
# --------------------------------------------------------------------- #
TEST_DB_NAME = os.environ.get("ARGOS_TEST_DB_NAME", "argos_test")

# Well-known dev DB name (argos.config.Secrets.POSTGRES_DB default). Hard
# reject this regardless of what the real .env resolves to — it's the one
# name we know for certain is never safe to DROP/CREATE as a scratch DB.
_HARDCODED_DEV_DB_NAME = "argos"


def _resolve_env_file() -> Path | None:
    """Mirror ``argos.config._resolve_env_file`` without importing
    ``argos.config`` — importing it here would freeze its module-level
    ``settings`` singleton against whatever ``POSTGRES_DB`` is in
    ``os.environ`` *before* we've had a chance to override it below, which
    would silently defeat this file's entire isolation mechanism for every
    test module that does ``from argos.config import settings``.
    """
    env_file_override = os.environ.get("ARGOS_ENV_FILE")
    if env_file_override:
        return Path(env_file_override)

    xdg = os.environ.get("XDG_CONFIG_HOME")
    xdg_base = Path(xdg) if xdg else Path.home() / ".config"
    xdg_path = xdg_base / "argos" / ".env"
    if xdg_path.exists():
        return xdg_path

    cwd_env = Path(".env")
    if cwd_env.exists():
        return cwd_env

    return None


def _real_dev_db_name() -> str:
    """Resolve the dev DB name the app would actually connect to, following
    the same precedence as ``argos.config.Secrets`` (explicit env var > .env
    file > hardcoded field default) — without importing ``argos.config``.
    """
    env_value = os.environ.get("POSTGRES_DB")
    if env_value:
        return env_value

    env_file = _resolve_env_file()
    if env_file is not None:
        from dotenv import dotenv_values

        file_value = dotenv_values(env_file).get("POSTGRES_DB")
        if file_value:
            return file_value

    return _HARDCODED_DEV_DB_NAME  # argos.config.Secrets.POSTGRES_DB default


_real_dev_db_name_resolved = _real_dev_db_name()
if TEST_DB_NAME in (_HARDCODED_DEV_DB_NAME, _real_dev_db_name_resolved):
    raise RuntimeError(
        f"ARGOS_TEST_DB_NAME={TEST_DB_NAME!r} collides with the dev database "
        f"name ({_real_dev_db_name_resolved!r}). The isolated-test-DB fixture "
        f"in this file runs `DROP DATABASE IF EXISTS \"{TEST_DB_NAME}\" WITH "
        f"(FORCE)` at session start — running it against the dev DB would "
        f"destroy it. Set ARGOS_TEST_DB_NAME to a distinct scratch DB name "
        f"(default: argos_test)."
    )

DEV_DB_NAME = _real_dev_db_name_resolved
"""개발자의 진짜 dev DB 이름 — 아래 ``POSTGRES_DB`` 덮어쓰기 **이전** 값.

덮어쓰고 나면 ``POSTGRES_DB``도 ``settings.database_url``도 스크래치 DB만
가리키므로, 그 뒤로는 dev DB 이름을 알아낼 방법이 없다. 자기만의 throwaway DB를
만들어 ``DROP``하는 테스트는 고른 이름을 이 값(그리고 ``TEST_DB_NAME``)과
비교한 뒤에 파괴적 작업을 해야 한다 —
``tests/test_migration_event_layer.py`` 참고.
"""

os.environ["POSTGRES_DB"] = TEST_DB_NAME


def _server_reachable(host: str, port: int, timeout: float = 1.0) -> bool:
    """True if a TCP connection to host:port succeeds quickly."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@functools.lru_cache(maxsize=None)
def _admin_reset_capable(
    host: str,
    port: int,
    user: str | None,
    password: str | None,
    timeout: float = 2.0,
) -> bool:
    """True only if the configured credentials can actually open an
    authenticated admin connection to the ``postgres`` maintenance DB *and*
    are allowed to create databases (``rolcreatedb`` or superuser).

    TCP reachability alone is not enough: an unrelated local Postgres may be
    listening on the same host/port while the Argos credentials fail to
    authenticate or lack ``CREATEDB`` (common on developer machines). Probing
    the full precondition here means the ``_isolated_test_database`` reset and
    every DB-backed test's ``skipif(not db_reachable(...))`` guard agree — so
    such an environment cleanly *skips* DB tests instead of crashing the whole
    suite (including pure unit tests) at session setup.

    Memoized: credentials are constant for a run, so the network probe runs at
    most once even though ``db_reachable`` is evaluated per DB-backed module.
    """
    import asyncio

    async def _probe() -> bool:
        import asyncpg

        try:
            conn = await asyncpg.connect(
                host=host,
                port=port,
                user=user,
                password=password,
                database="postgres",
                timeout=timeout,
            )
        except (OSError, asyncpg.PostgresError, asyncio.TimeoutError):
            return False
        try:
            # rolsuper implies CREATEDB even when rolcreatedb is false.
            return bool(
                await conn.fetchval(
                    "SELECT rolcreatedb OR rolsuper FROM pg_roles "
                    "WHERE rolname = current_user"
                )
            )
        except asyncpg.PostgresError:
            return False
        finally:
            await conn.close()

    try:
        return asyncio.run(_probe())
    except Exception:
        return False


def db_reachable(url: str) -> bool:
    """True if the Postgres server behind ``url`` (a SQLAlchemy URL string) is
    genuinely usable for the isolated-test-DB workflow: TCP-reachable **and**
    the configured credentials can authenticate and create databases.

    This is stricter than a bare TCP probe on purpose — see
    ``_admin_reset_capable``. DB-backed test modules import this as their
    ``skipif`` guard, so gating on the same precondition the session fixture
    needs keeps them in lockstep: a foreign/unauthorized Postgres on the
    configured host/port makes DB tests skip rather than error.
    """
    from sqlalchemy.engine.url import make_url

    parsed = make_url(url)
    host = parsed.host or "localhost"
    port = parsed.port or 5432
    if not _server_reachable(host, port):
        return False
    return _admin_reset_capable(host, port, parsed.username, parsed.password)


@pytest.fixture(scope="session", autouse=True)
def _isolated_test_database():
    """(Re)create the scratch test DB once per pytest session.

    No-op unless the configured Postgres is genuinely usable — i.e. the same
    ``db_reachable`` precondition (TCP + auth + CREATEDB) that DB-backed tests
    gate their ``skipif`` on. This means:

    * Release CI (no DB service): TCP fails → no-op, DB tests self-skip.
    * A developer machine with an *unrelated* Postgres on the configured
      host/port (mismatched Argos creds, or an app user without ``CREATEDB``):
      the auth/privilege probe fails → no-op, DB tests self-skip. The suite is
      never taken down at session setup — pure unit tests still run.

    The DROP/CREATE is additionally wrapped so any residual admin error
    (e.g. a race that revokes ``CREATEDB`` between probe and reset) degrades to
    a warning + no-op rather than crashing every test's setup.
    """
    from argos.config import settings

    db_url = settings.database_url  # already resolves to the scratch DB
    from sqlalchemy.engine.url import make_url

    parsed = make_url(db_url)
    host = parsed.host or "localhost"
    port = parsed.port or 5432

    if not db_reachable(db_url):
        yield
        return

    import asyncio

    async def _reset() -> None:
        import asyncpg

        admin_conn = await asyncpg.connect(
            host=host,
            port=port,
            user=parsed.username,
            password=parsed.password,
            database="postgres",
        )
        try:
            # FORCE disconnects any lingering sessions from a prior crashed
            # run so DROP DATABASE never hangs/errors on "in use" (PG13+).
            await admin_conn.execute(
                f'DROP DATABASE IF EXISTS "{TEST_DB_NAME}" WITH (FORCE)'
            )
            await admin_conn.execute(f'CREATE DATABASE "{TEST_DB_NAME}"')
        finally:
            await admin_conn.close()

        test_conn = await asyncpg.connect(
            host=host,
            port=port,
            user=parsed.username,
            password=parsed.password,
            database=TEST_DB_NAME,
        )
        try:
            await test_conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await test_conn.execute('CREATE EXTENSION IF NOT EXISTS "uuid-ossp"')
        finally:
            await test_conn.close()

        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        from argos.models.base import Base

        engine = create_async_engine(db_url, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
        finally:
            await engine.dispose()

    try:
        asyncio.run(_reset())
    except Exception as exc:  # pragma: no cover - defensive setup guard
        import asyncpg

        if isinstance(exc, (OSError, asyncpg.PostgresError)):
            import warnings

            warnings.warn(
                f"Skipping isolated-test-DB reset: admin reset failed against "
                f"{host}:{port} ({type(exc).__name__}: {exc}). DB-backed tests "
                f"will fail/skip via their own guards; unit tests are "
                f"unaffected.",
                RuntimeWarning,
                stacklevel=2,
            )
            yield
            return
        raise
    yield


@pytest.fixture
def sample_uuid():
    """테스트용 고정 UUID."""
    return uuid.UUID("12345678-1234-5678-1234-567812345678")


@pytest.fixture
def sample_datetime():
    """테스트용 고정 datetime."""
    return datetime(2026, 4, 3, 12, 0, 0, tzinfo=timezone.utc)


def _graph_libs_available() -> bool:
    """igraph/leidenalg 설치 여부. import 실패를 skip 사유로 바꾼다."""
    from argos.brain.graph_backend import graph_libs_available

    return graph_libs_available()


requires_graph_libs = pytest.mark.skipif(
    not _graph_libs_available(),
    reason=(
        "python-igraph/leidenalg가 없다 — 재군집 테스트를 건너뛴다 "
        "(설치: uv sync --all-extras)"
    ),
)
"""재군집 테스트용 공용 skip 마커.

릴리스 CI는 `uv sync --extra dev`로 돌아 이 라이브러리가 없다. 마커가 없으면
그 CI에서 pytest가 깨지고 다음 태그의 PyPI 배포가 막힌다.
"""


@pytest.fixture(autouse=True)
def _no_live_body_enrichment(monkeypatch):
    """ARG-309: run_full_pipeline이 실제 기사 페이지를 가져오지 않게 한다.

    큐에서 꺼낸 짧은 항목은 네트워크로 보강되므로, 파이프라인을 도는 기존
    테스트가 라이브 HTTP를 치지 않도록 기본은 아무것도 안 하는 가짜로 둔다.
    보강 동작을 검증하는 테스트는 자기 monkeypatch로 다시 덮어쓴다.
    """
    from argos.crawler.body_enrich import EnrichReport

    async def _noop(items, **_kwargs):
        return EnrichReport()

    monkeypatch.setattr("argos.crawler.pipeline.enrich_bodies", _noop)


# --------------------------------------------------------------------- #
# 실제 Ollama 차단 — 테스트는 로컬 Ollama(11434)에 닿지 않는다.
#
# mock이 빠진 경로(예: 새 사건 이름 짓기)가 개발 머신에서 실제 모델을 올려
# VRAM을 차지하고 다른 LLM 작업과 충돌했다. 릴리스 CI에는 Ollama가 없으므로
# 연결 단계에서 "연결 거부"를 내면 CI와 같은 결과가 된다. respx/MockTransport
# 로 가로챈 요청은 소켓을 열지 않으므로 영향이 없다.
# --------------------------------------------------------------------- #
_OLLAMA_PORT = 11434


def _is_ollama_target(host, port) -> bool:
    return port is not None and int(port) == _OLLAMA_PORT


@pytest.fixture(autouse=True)
def _block_real_ollama(monkeypatch):
    import asyncio.base_events

    real_create_connection = asyncio.base_events.BaseEventLoop.create_connection
    real_socket_create_connection = socket.create_connection

    async def guarded_create_connection(self, protocol_factory, host=None, port=None, *args, **kwargs):
        if _is_ollama_target(host, port):
            raise ConnectionRefusedError(f"테스트 중 실제 Ollama 연결 차단 ({host}:{port})")
        return await real_create_connection(self, protocol_factory, host, port, *args, **kwargs)

    def guarded_socket_create_connection(address, *args, **kwargs):
        if _is_ollama_target(*address[:2]):
            raise ConnectionRefusedError(f"테스트 중 실제 Ollama 연결 차단 ({address[0]}:{address[1]})")
        return real_socket_create_connection(address, *args, **kwargs)

    monkeypatch.setattr(asyncio.base_events.BaseEventLoop, "create_connection", guarded_create_connection)
    monkeypatch.setattr(socket, "create_connection", guarded_socket_create_connection)


@pytest.fixture(autouse=True)
def _instant_launchctl_waits(monkeypatch):
    """scheduler.bootstrap_plist 의 bootout 대기·재시도 sleep 을 즉시로 만든다.

    가짜 launchctl 은 대개 ``print`` 에 항상 "loaded" 로 답해서, 실제 sleep 이면
    job 하나마다 대기 상한(~10초)을 다 채운다.
    """
    from argos import scheduler

    monkeypatch.setattr(scheduler, "_sleep", lambda _seconds: None)


# --------------------------------------------------------------------- #
# ARG-332: 실제 LaunchAgents / launchctl 보호
# --------------------------------------------------------------------- #
# ``scheduler._DEFAULT_LAUNCH_AGENTS`` 는 import 시점에 ``Path.home()`` 으로 한 번
# 계산된다. 그래서 테스트에서 HOME 을 바꿔도 이미 굳어진 실제 경로는 안 바뀐다.
# ``isolated_paths`` 없이 ``main(["schedule", "uninstall"])`` 을 부른 테스트 하나가
# 운영 맥의 실제 plist(web/correct/classify)를 pytest 때마다 지웠다.
_REAL_LAUNCH_AGENTS = (Path.home() / "Library" / "LaunchAgents").resolve()


def _is_real_launch_agents_path(path) -> bool:
    """``path`` 가 실제 LaunchAgents 디렉터리이거나 그 하위인지."""
    try:
        p = Path(os.fspath(path)).absolute()
        p = p.parent.resolve(strict=False) / p.name
    except (TypeError, ValueError):
        return False
    return p == _REAL_LAUNCH_AGENTS or _REAL_LAUNCH_AGENTS in p.parents


@pytest.fixture(autouse=True)
def _guard_real_launchd(monkeypatch):
    """테스트가 실제 ``~/Library/LaunchAgents`` 를 쓰거나 지우거나 실제 launchctl 을
    부르면 즉시 실패시킨다 (ARG-332).

    경로를 임시 폴더로 돌리는 게 아니라 **막고 시끄럽게 실패**한다 — 격리를
    빠뜨린 테스트가 조용히 통과하지 못하게 하려는 것이다. 읽기는 막지 않는다.
    테스트는 ``isolated_paths`` 로 경로를, 가짜 ``_run_launchctl`` 로 launchctl 을
    직접 대체해야 한다(그 monkeypatch 가 이 가드를 덮어쓴다).
    """
    from argos import scheduler

    def violate(op: str, path) -> None:
        pytest.fail(
            f"테스트가 실제 LaunchAgents 경로를 건드리려 함: {op} {path} — "
            "isolated_paths 픽스처로 scheduler._DEFAULT_LAUNCH_AGENTS 를 임시 경로로 돌릴 것",
            pytrace=False,
        )

    def wrap_path_method(name: str, targets=lambda self, *a, **k: [self]):
        orig = getattr(Path, name)

        @functools.wraps(orig)
        def wrapper(self, *args, **kwargs):
            for t in targets(self, *args, **kwargs):
                if _is_real_launch_agents_path(t):
                    violate(f"Path.{name}", t)
            return orig(self, *args, **kwargs)

        monkeypatch.setattr(Path, name, wrapper)

    for name in ("unlink", "write_bytes", "write_text", "touch"):
        wrap_path_method(name)
    for name in ("rename", "replace"):
        wrap_path_method(name, lambda self, target, *a, **k: [self, target])

    orig_open = Path.open

    @functools.wraps(orig_open)
    def guarded_open(self, mode="r", *args, **kwargs):
        if any(c in mode for c in "wax+") and _is_real_launch_agents_path(self):
            violate(f"Path.open({mode!r})", self)
        return orig_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)

    for os_name in ("unlink", "remove"):
        orig_os = getattr(os, os_name)

        def make(orig_os=orig_os, os_name=os_name):
            @functools.wraps(orig_os)
            def guarded(path, *args, **kwargs):
                if _is_real_launch_agents_path(path):
                    violate(f"os.{os_name}", path)
                return orig_os(path, *args, **kwargs)

            return guarded

        monkeypatch.setattr(os, os_name, make())

    # 실제 설치 경로(scheduler.install_plist)는 내장 open(tmp, "w") → os.replace 로
    # 쓴다. Path 메서드만 감싸면 이 경로가 조용히 통과하므로 함께 막는다.
    for os_name in ("rename", "replace"):
        orig_os = getattr(os, os_name)

        def make_two(orig_os=orig_os, os_name=os_name):
            @functools.wraps(orig_os)
            def guarded(src, dst, *args, **kwargs):
                for t in (src, dst):
                    if _is_real_launch_agents_path(t):
                        violate(f"os.{os_name}", t)
                return orig_os(src, dst, *args, **kwargs)

            return guarded

        monkeypatch.setattr(os, os_name, make_two())

    orig_builtin_open = builtins.open

    @functools.wraps(orig_builtin_open)
    def guarded_builtin_open(file, mode="r", *args, **kwargs):
        if (
            isinstance(mode, str)
            and any(c in mode for c in "wax+")
            and _is_real_launch_agents_path(file)
        ):
            violate(f"open({mode!r})", file)
        return orig_builtin_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_builtin_open)

    def guarded_launchctl(args):
        pytest.fail(
            f"테스트가 실제 launchctl을 부르려 함: launchctl {' '.join(args)} — "
            "scheduler._run_launchctl 을 가짜로 대체할 것",
            pytrace=False,
        )

    monkeypatch.setattr(scheduler, "_run_launchctl", guarded_launchctl)


# --------------------------------------------------------------------- #
# ARG-334: 실제 모델 순번 잠금 보호
# --------------------------------------------------------------------- #
# 모델 순번(``brain/model_turn``)은 운영 맥의 실제 잠금 파일을 프로세스 간에
# 공유한다. 테스트가 그걸 쥐면 돌고 있는 실제 작업을 막거나 기다리게 된다.
def _real_turn_lock_paths() -> set[Path]:
    paths = {Path.home() / ".local" / "state" / "argos" / "model_turn.lock"}
    xdg = os.environ.get("XDG_STATE_HOME")
    if xdg:
        paths.add(Path(xdg) / "argos" / "model_turn.lock")
    return {p.absolute() for p in paths}


_REAL_TURN_LOCKS = _real_turn_lock_paths()


@pytest.fixture(autouse=True)
def _isolate_model_turn(monkeypatch, tmp_path):
    """매 테스트의 순번 잠금 파일을 ``tmp_path`` 아래로 돌리고, 실제 기본 경로를
    열려 하면 즉시 실패시킨다 (ARG-334).

    env 를 돌리는 것만으로는 부족하다 — ``delenv`` 하거나 격리를 빠뜨린 테스트가
    조용히 실제 경로를 쓰지 못하게 열기 지점에서 막는다.
    """
    from argos.brain import model_turn

    monkeypatch.setenv(model_turn.LOCK_ENV, str(tmp_path / "model_turn.lock"))
    real_open = model_turn._open_lock

    def guarded_open(path):
        if Path(os.fspath(path)).absolute() in _REAL_TURN_LOCKS:
            pytest.fail(
                f"테스트가 실제 모델 순번 잠금 파일을 열려 함: {path} — "
                f"{model_turn.LOCK_ENV} 를 tmp 경로로 돌릴 것",
                pytrace=False,
            )
        return real_open(path)

    monkeypatch.setattr(model_turn, "_open_lock", guarded_open)


# --------------------------------------------------------------------- #
# ARG-358: 실제 배정 실패 기억 파일 보호
# --------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _isolate_assign_memory(monkeypatch, tmp_path):
    """``taxonomy assign``이 실패 기억을 ``tmp_path`` 아래에만 읽고 쓰게 한다."""
    from argos.brain import assign_memory

    path = tmp_path / "assign_failures.json"
    monkeypatch.setattr(assign_memory, "default_path", lambda: path)
