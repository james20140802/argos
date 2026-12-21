"""ARG-340 DB integration test — event_relations migration round trip.

``alembic upgrade head`` -> ``downgrade`` (이 리비전의 부모로) -> ``upgrade head``가
기존 사건 행을 잃지 않고, 관계 표의 약속(쌍당 한 줄, 자기 자신과의 관계 금지,
판정 값 Follows/NotFollows 제한, 사건 삭제 시 관계 줄도 함께 삭제)이 DB에서 실제로
걸리는지 확인한다.

구조와 안전장치는 ``tests/test_migration_entity_aliases.py``를 따른다: 실행마다 새
무작위 이름의 임시 DB(``argos_migration_test_<random>``)에서만 돌고 자기가 만든
DB만 드롭하며, Postgres가 없으면(릴리즈 CI) 통째로 skip한다. dev DB(``argos``)와
pytest 스크래치 DB에는 DDL을 실행하지 않는다.
"""
from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import pytest
from sqlalchemy.engine.url import make_url

from argos.config import settings
from tests.conftest import DEV_DB_NAME, TEST_DB_NAME
from tests.conftest import db_reachable as _db_reachable

_BASE_URL: str = settings.database_url
_MIGRATION_DB_NAME = f"argos_migration_test_{uuid.uuid4().hex[:12]}"
_REPO_ROOT = Path(__file__).resolve().parents[1]
_REVISION = "f02bef148e2d"
_TABLE = "event_relations"
_ENUM = "event_relation_verdict"


def _down_revision() -> str:
    """이 리비전의 부모. rebase로 down_revision이 바뀔 수 있으므로 읽어서 쓴다."""
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config()
    cfg.set_main_option("script_location", str(_REPO_ROOT / "alembic"))
    revision = ScriptDirectory.from_config(cfg).get_revision(_REVISION)
    assert revision is not None and isinstance(revision.down_revision, str)
    return revision.down_revision


@pytest.fixture(scope="module", autouse=True)
def _require_db():
    if not _db_reachable(_BASE_URL):
        pytest.skip(
            "pgvector DB not reachable — skipping ARG-340 event_relations "
            "migration round-trip test (start the Docker DB to run it)"
        )
    if _MIGRATION_DB_NAME in (DEV_DB_NAME, TEST_DB_NAME):
        raise RuntimeError(
            f"migration test DB name {_MIGRATION_DB_NAME!r} collides with the dev/scratch DB"
        )


def _connect_params() -> dict:
    parsed = make_url(_BASE_URL)
    return {
        "host": parsed.host or "localhost",
        "port": parsed.port or 5432,
        "user": parsed.username,
        "password": parsed.password,
    }


async def _create_migration_db() -> None:
    import asyncpg

    params = _connect_params()
    admin = await asyncpg.connect(database="postgres", **params)
    try:
        await admin.execute(f'CREATE DATABASE "{_MIGRATION_DB_NAME}"')
    finally:
        await admin.close()
    conn = await asyncpg.connect(database=_MIGRATION_DB_NAME, **params)
    try:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute('CREATE EXTENSION IF NOT EXISTS "uuid-ossp"')
    finally:
        await conn.close()


async def _drop_migration_db() -> None:
    import asyncpg

    admin = await asyncpg.connect(database="postgres", **_connect_params())
    try:
        await admin.execute(f'DROP DATABASE IF EXISTS "{_MIGRATION_DB_NAME}" WITH (FORCE)')
    finally:
        await admin.close()


async def _scalar(sql: str, *args):
    import asyncpg

    conn = await asyncpg.connect(database=_MIGRATION_DB_NAME, **_connect_params())
    try:
        return await conn.fetchval(sql, *args)
    finally:
        await conn.close()


async def _table_exists() -> bool:
    return await _scalar(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = $1)",
        _TABLE,
    )


async def _enum_exists() -> bool:
    return await _scalar("SELECT EXISTS (SELECT 1 FROM pg_type WHERE typname = $1)", _ENUM)


async def _seed_events() -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    import asyncpg

    early, middle, late = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    conn = await asyncpg.connect(database=_MIGRATION_DB_NAME, **_connect_params())
    try:
        await conn.execute(
            "INSERT INTO tech_events (id, title, occurred_at) VALUES "
            "($1, 'launch', now() - interval '30 days'), "
            "($2, 'benchmark', now() - interval '10 days'), "
            "($3, 'adoption', now())",
            early,
            middle,
            late,
        )
    finally:
        await conn.close()
    return early, middle, late


_INSERT = (
    f"INSERT INTO {_TABLE} "
    "(id, from_event_id, to_event_id, verdict, reasoning, model, prompt_version, input_sha) "
    "VALUES (uuid_generate_v4(), $1, $2, $3, $4, 'qwen3:8b', '1', $5)"
)


async def _exercise_constraints(early: uuid.UUID, middle: uuid.UUID, late: uuid.UUID) -> None:
    import asyncpg

    conn = await asyncpg.connect(database=_MIGRATION_DB_NAME, **_connect_params())
    try:
        # 이어짐과 이어지지 않음 모두 같은 표에 들어간다.
        await conn.execute(_INSERT, early, middle, "Follows", "벤치마크가 출시 모델을 다룬다", "a" * 40)
        await conn.execute(_INSERT, middle, late, "NotFollows", None, "b" * 64)
        await conn.execute(_INSERT, early, late, "Follows", "출시 모델 도입", "c" * 40)

        # 같은 (앞, 뒤) 쌍은 한 줄뿐 — 두 번째 줄은 거부된다.
        with pytest.raises(asyncpg.UniqueViolationError):
            await conn.execute(_INSERT, early, middle, "NotFollows", None, "d" * 40)

        # 앞 사건과 뒤 사건이 같은 줄은 거부된다.
        with pytest.raises(asyncpg.CheckViolationError):
            await conn.execute(_INSERT, early, early, "Follows", None, "e" * 40)

        # 판정 칸에는 Follows / NotFollows 외의 값이 들어가지 않는다.
        with pytest.raises(asyncpg.InvalidTextRepresentationError):
            await conn.execute(_INSERT, late, early, "Causes", None, "f" * 40)

        # 다시 판정은 그 줄을 바꿔 쓴다(이력 없음).
        await conn.execute(
            f"UPDATE {_TABLE} SET verdict = 'NotFollows', reasoning = NULL, input_sha = $3 "
            "WHERE from_event_id = $1 AND to_event_id = $2",
            early,
            middle,
            "g" * 40,
        )
        assert await conn.fetchval(f"SELECT count(*) FROM {_TABLE}") == 3

        # 사건 행을 지우면 그 사건이 낀 관계 줄도 지워진다(앞·뒤 어느 쪽이든).
        await conn.execute("DELETE FROM tech_events WHERE id = $1", middle)
        remaining = await conn.fetch(f"SELECT from_event_id, to_event_id FROM {_TABLE}")
        assert [(r["from_event_id"], r["to_event_id"]) for r in remaining] == [(early, late)]
    finally:
        await conn.close()


def _run_alembic(fn_name: str, revision: str) -> None:
    """임시 DB에만 alembic을 돌린다 (``test_migration_event_layer._run_alembic`` 참고)."""
    from alembic import command
    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option("script_location", str(_REPO_ROOT / "alembic"))
    original_db = settings.secrets.POSTGRES_DB
    settings.secrets.POSTGRES_DB = _MIGRATION_DB_NAME
    try:
        getattr(command, fn_name)(cfg, revision)
    finally:
        settings.secrets.POSTGRES_DB = original_db


def test_event_relations_migration_round_trip():
    # alembic이 내부에서 asyncio.run()을 쓰므로 동기 테스트로 둔다.
    asyncio.run(_create_migration_db())
    try:
        _run_alembic("upgrade", "head")
        assert asyncio.run(_table_exists()) is True
        assert asyncio.run(_enum_exists()) is True

        early, middle, late = asyncio.run(_seed_events())
        asyncio.run(_exercise_constraints(early, middle, late))

        # 한 단계 내리면 표와 enum이 사라지고, 사건 행은 그대로다.
        _run_alembic("downgrade", _down_revision())
        assert asyncio.run(_table_exists()) is False
        assert asyncio.run(_enum_exists()) is False
        assert asyncio.run(_scalar("SELECT count(*) FROM tech_events")) == 2

        _run_alembic("upgrade", "head")
        assert asyncio.run(_table_exists()) is True
        assert asyncio.run(_enum_exists()) is True
        assert asyncio.run(_scalar(f"SELECT count(*) FROM {_TABLE}")) == 0
    finally:
        asyncio.run(_drop_migration_db())
