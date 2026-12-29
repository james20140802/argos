"""다시 요약에 실패한 사건을 실행 사이에 기억한다 — ARG-354.

``{"<사건 id>": "<마지막 시도 UTC 시각>"}`` JSON 파일. 대상 순서만 바꾸는 데
쓰므로, 읽거나 쓰지 못해도 예외 없이 경고만 남긴다(기억이 비면 예전 순서).
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from argos.private_files import write_private_bytes

logger = logging.getLogger(__name__)


def default_path() -> Path:
    base = os.environ.get("XDG_STATE_HOME")
    root = Path(base) if base else Path.home() / ".local" / "state"
    return root / "argos" / "resummarize_failures.json"


def _read(path: Path) -> dict[uuid.UUID, datetime]:
    """파일을 읽는다. 못 읽으면 빈 값, 깨진 항목은 그것만 버린다."""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        items = list(rows.items())
    except FileNotFoundError:
        return {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("resummarize memory unreadable (%s): %r", path, exc)
        return {}
    entries: dict[uuid.UUID, datetime] = {}
    for key, value in items:
        try:
            event_id = uuid.UUID(key)
            at = datetime.fromisoformat(value)
        except (ValueError, TypeError):
            logger.warning("resummarize memory %s: bad entry skipped", path)
            continue
        entries[event_id] = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    return entries


def load_failed(path: Path | None = None) -> list[uuid.UUID]:
    """실패한 사건 id. 마지막 시도가 오래된 것부터(같으면 id 순)."""
    try:
        entries = _read(path or default_path())
        return sorted(entries, key=lambda i: (entries[i], i))
    except Exception as exc:  # noqa: BLE001
        logger.warning("resummarize memory load failed: %r", exc)
        return []


def record_run(
    *,
    failed: Iterable[uuid.UUID],
    succeeded: Iterable[uuid.UUID],
    now: datetime | None = None,
    path: Path | None = None,
) -> None:
    """이번 실행 결과를 반영한다. 성공은 지우고 실패는 ``now``로 적는다."""
    try:
        path = path or default_path()
        before = _read(path)
        entries = dict(before)
        for event_id in succeeded:
            entries.pop(event_id, None)
        at = now or datetime.now(timezone.utc)
        for event_id in failed:
            entries[event_id] = at
        if entries == before:
            return
        payload = {str(i): when.isoformat() for i, when in entries.items()}
        write_private_bytes(path, json.dumps(payload).encode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("resummarize memory not saved: %r", exc)
