"""ARG-345 DB integration test — 신고 기록 표 마이그레이션 왕복.

``alembic upgrade head`` -> ``downgrade`` (이 리비전의 부모로) -> ``upgrade head``가
기존 이름·사건 행을 잃지 않고, 세 표의 약속(대상이 지워져도 신고는 남음, 사건 섞임은
유효한 신고가 하나뿐, 끊은 쌍은 순서 없이 한 줄, 고정은 이름당 한 줄)이 DB에서 실제로
걸리는지 확인한다.

구조와 안전장치는 ``tests/test_migration_event_relations.py``와 같다: 무작위 이름의
임시 DB에서만 돌고 자기가 만든 DB만 드롭하며, Postgres가 없으면 통째로 skip한다.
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
_REVISION = "c632629cf41d"
_TABLES = ("classification_reports", "entity_pair_blocks", "not_technology_pins")
_ENUMS = ("classification_report_kind", "entity_pair_block_kind")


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
            "pgvector DB not reachable — skipping ARG-345 classification "
            "report migration round-trip test (start the Docker DB to run it)"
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


async def _existing_tables() -> set[str]:
    found = await _scalar(
        "SELECT array_agg(table_name::text) FROM information_schema.tables "
        "WHERE table_name = ANY($1::text[])",
        list(_TABLES),
    )
    return set(found or ())


async def _existing_enums() -> set[str]:
    found = await _scalar(
        "SELECT array_agg(typname::text) FROM pg_type WHERE typname = ANY($1::text[])",
        list(_ENUMS),
    )
    return set(found or ())


_REPORT = (
    "INSERT INTO classification_reports "
    "(id, kind, entity_id, other_entity_id, event_id, target_name, before, after) "
    "VALUES (uuid_generate_v4(), $1, $2, $3, $4, $5, '{}', '{}')"
)
_BLOCK = (
    "INSERT INTO entity_pair_blocks (id, kind, low_entity_id, high_entity_id) "
    "VALUES (uuid_generate_v4(), $1, $2, $3)"
)
_PIN = "INSERT INTO not_technology_pins (id, entity_id) VALUES (uuid_generate_v4(), $1)"


async def _exercise_constraints() -> None:
    import asyncpg

    low, high = sorted((uuid.uuid4(), uuid.uuid4()))
    event = uuid.uuid4()
    conn = await asyncpg.connect(database=_MIGRATION_DB_NAME, **_connect_params())
    try:
        for entity_id, name in ((low, "Scion"), (high, "Scion-35B")):
            await conn.execute(
                "INSERT INTO entities (id, name, normalized_key) VALUES ($1, $2, $3)",
                entity_id,
                name,
                name.lower(),
            )
        await conn.execute(
            "INSERT INTO tech_events (id, title, occurred_at) VALUES ($1, 'launch', now())", event
        )

        # 다섯 종류가 모두 들어가고, 이름에 대한 반복 신고는 모두 남는다.
        for kind in ("WrongBranch", "WrongBranch", "NotTechnology"):
            await conn.execute(_REPORT, kind, low, None, None, "Scion")
        for kind in ("NotSimilar", "WronglyMerged"):
            await conn.execute(_REPORT, kind, low, high, None, "Scion")
        await conn.execute(_REPORT, "MixedEvent", None, None, event, "launch")

        # 되돌리지 않은 사건 섞임 신고는 사건당 하나. 되돌린 뒤에는 다시 신고할 수 있다.
        with pytest.raises(asyncpg.UniqueViolationError):
            await conn.execute(_REPORT, "MixedEvent", None, None, event, "launch")
        await conn.execute(
            "UPDATE classification_reports SET reverted_at = now() WHERE kind = 'MixedEvent'"
        )
        await conn.execute(_REPORT, "MixedEvent", None, None, event, "launch")

        # 종류와 맞지 않는 대상은 거부된다.
        with pytest.raises(asyncpg.CheckViolationError):
            await conn.execute(_REPORT, "MixedEvent", low, None, event, "launch")
        with pytest.raises(asyncpg.CheckViolationError):
            await conn.execute(_REPORT, "WrongBranch", low, None, event, "Scion")

        # 같은 쌍이라도 종류가 다르면 따로 끊는다. 뒤집힌 쌍과 자기 자신은 거부된다.
        await conn.execute(_BLOCK, "NotSimilar", low, high)
        await conn.execute(_BLOCK, "NotAlias", low, high)
        with pytest.raises(asyncpg.UniqueViolationError):
            await conn.execute(_BLOCK, "NotAlias", low, high)
        with pytest.raises(asyncpg.CheckViolationError):
            await conn.execute(_BLOCK, "NotAlias", high, low)
        with pytest.raises(asyncpg.CheckViolationError):
            await conn.execute(_BLOCK, "NotAlias", low, low)

        await conn.execute(_PIN, low)
        with pytest.raises(asyncpg.UniqueViolationError):
            await conn.execute(_PIN, low)

        # 대상이 지워지면 끊은 쌍과 고정은 사라지고, 신고 기록은 이름과 함께 남는다.
        await conn.execute("DELETE FROM entities WHERE id = $1", low)
        await conn.execute("DELETE FROM tech_events WHERE id = $1", event)
        assert await conn.fetchval("SELECT count(*) FROM entity_pair_blocks") == 0
        assert await conn.fetchval("SELECT count(*) FROM not_technology_pins") == 0
        rows = await conn.fetch(
            "SELECT target_name, entity_id, event_id FROM classification_reports"
        )
        assert len(rows) == 7
        assert {r["target_name"] for r in rows} == {"Scion", "launch"}
        assert all(r["entity_id"] is None and r["event_id"] is None for r in rows)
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


def test_classification_report_migration_round_trip():
    # alembic이 내부에서 asyncio.run()을 쓰므로 동기 테스트로 둔다.
    asyncio.run(_create_migration_db())
    try:
        _run_alembic("upgrade", "head")
        assert asyncio.run(_existing_tables()) == set(_TABLES)
        assert asyncio.run(_existing_enums()) == set(_ENUMS)

        asyncio.run(_exercise_constraints())

        # 한 단계 내리면 표와 enum이 사라지고, 이름 행은 그대로다.
        _run_alembic("downgrade", _down_revision())
        assert asyncio.run(_existing_tables()) == set()
        assert asyncio.run(_existing_enums()) == set()
        assert asyncio.run(_scalar("SELECT count(*) FROM entities")) == 1

        _run_alembic("upgrade", "head")
        assert asyncio.run(_existing_tables()) == set(_TABLES)
        assert asyncio.run(_existing_enums()) == set(_ENUMS)
        assert asyncio.run(_scalar("SELECT count(*) FROM classification_reports")) == 0
    finally:
        asyncio.run(_drop_migration_db())
