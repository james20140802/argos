"""배정에 거듭 실패하는 이름을 실행 사이에 기억한다 — ARG-358.

``{"<대표 키>": {"display", "stage", "reason", "count"}}`` JSON 파일. 출력에만 쓰고
대상에서 빼지 않으므로, 읽거나 쓰지 못해도 예외 없이 경고만 남긴다.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Collection, Iterable, Mapping

from argos.brain.tech_classify import AssignFailure, failure_label, stage_label
from argos.private_files import write_private_bytes

logger = logging.getLogger(__name__)

_LINE_NAMES = 20  # 한 줄에 적는 이름 수


@dataclass(frozen=True)
class Streak:
    display: str
    stage: str  # "describe" | "assign"
    reason: str  # tech_classify.FailureReason
    count: int  # 같은 단계·같은 이유로 이어진 실행 수


def default_path() -> Path:
    base = os.environ.get("XDG_STATE_HOME")
    root = Path(base) if base else Path.home() / ".local" / "state"
    return root / "argos" / "assign_failures.json"


def _entry(value: object) -> Streak | None:
    if not isinstance(value, dict):
        return None
    display, stage = value.get("display"), value.get("stage")
    reason, count = value.get("reason"), value.get("count")
    if not (isinstance(display, str) and isinstance(reason, str)):
        return None
    if stage not in ("describe", "assign"):
        return None
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return None
    return Streak(display, stage, reason, count)


def load(path: Path | None = None) -> dict[str, Streak]:
    """파일을 읽는다. 못 읽으면 빈 값, 깨진 항목은 그것만 버린다."""
    try:
        path = path or default_path()
        items = list(json.loads(path.read_text(encoding="utf-8")).items())
    except FileNotFoundError:
        return {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("assign memory unreadable (%s): %r", path, exc)
        return {}
    entries: dict[str, Streak] = {}
    for key, value in items:
        streak = _entry(value)
        if streak is None:
            logger.warning("assign memory %s: bad entry skipped", path)
            continue
        entries[key] = streak
    return entries


def advance(
    before: Mapping[str, Streak],
    failures: Iterable[AssignFailure],
    succeeded: Iterable[str],
) -> dict[str, Streak]:
    """이번 실행을 반영한 새 기억. 성공은 지우고, 같은 실패가 이어지면 하나 더한다."""
    entries = dict(before)
    for key in succeeded:
        entries.pop(key, None)
    for f in failures:
        old = before.get(f.key)
        same = old is not None and (old.stage, old.reason) == (f.stage, f.reason)
        entries[f.key] = Streak(f.display, f.stage, f.reason, old.count + 1 if same else 1)
    return entries


def save(entries: Mapping[str, Streak], path: Path | None = None) -> None:
    try:
        payload = {key: asdict(s) for key, s in entries.items()}
        write_private_bytes(path or default_path(), json.dumps(payload).encode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("assign memory not saved: %r", exc)


def streak_lines(streaks: Mapping[str, Streak], failed_keys: Collection[str]) -> list[str]:
    """이번에도 실패한 이름 중 두 번 이상 이어진 것을 (단계, 이유)마다 한 줄로."""
    groups: dict[tuple[str, str], list[Streak]] = {}
    for key, s in streaks.items():
        if key in failed_keys and s.count >= 2:
            groups.setdefault((s.stage, s.reason), []).append(s)
    lines = []
    # 설명 단계를 배정 단계보다 먼저 적는다.
    for stage, reason in sorted(groups, key=lambda g: (g[0] != "describe", g[1])):
        found = sorted(groups[stage, reason], key=lambda s: (-s.count, s.display))
        names = ", ".join(f"{s.display} {s.count}회" for s in found[:_LINE_NAMES])
        if len(found) > _LINE_NAMES:
            names += f" 외 {len(found) - _LINE_NAMES}개"
        lines.append(f"🔁 연속 실패 — {stage_label(stage)}, {failure_label(reason)}: {names}")
    return lines
