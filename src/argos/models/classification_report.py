"""더보기 메뉴에서 한 신고의 기록 (ARG-345, 상위 ARG-317).

신고 한 번에 한 행이고 지우지 않는다. 되돌린 신고도 ``reverted_at``만 채워 남긴다 —
신고 목록과 자동 분류 평가(ARG-351)가 이 표를 읽는다.

* **대상**: 이름에 대한 신고는 ``entity_id``, 사건에 대한 신고(``MixedEvent``)는
  ``event_id``를 쓴다. 이름이 둘 필요한 신고는 둘째를 ``other_entity_id``에 둔다
  (``NotSimilar``의 상대 기술, ``WronglyMerged``에서 떼어낸 이름).
* **대상이 지워져도 기록은 남는다**: 세 FK는 모두 SET NULL이고, 신고할 때의 이름·사건
  제목을 ``target_name`` / ``other_name``에 함께 적는다 (2026-12-25 결정). 프로젝트의
  CASCADE 관례와 다른 유일한 자리다 — 지워진 이름일수록 평가에 쓸모가 있다.
* **되돌리기**: ``before``가 신고 직전 상태를 통째로 담아, 이 행 하나로 복원한다.
  ``after``는 신고로 정해진 상태(평가의 정답)다. 갈래는 나중에 지워질 수 있으니 id와
  이름을 함께 담는다. 신고 종류마다 담을 내용은 쓰는 쪽(ARG-346~350)이 정한다.
* **반복 신고**: 모두 남는다. 단 사건 섞임은 되돌리지 않은 신고가 사건당 하나뿐이다
  (부분 UNIQUE 인덱스).

``Entity``·``TechEvent``에는 관계(relationship)를 달지 않는다. 관계를 달면 이름이나
사건을 지우는 기존 코드가 이 표를 건드리게 된다.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, Enum, ForeignKey, Index, String, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from argos.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class ReportKind(str, enum.Enum):
    """신고 종류 — 메뉴 항목 하나에 하나씩."""

    WRONG_BRANCH = "WrongBranch"
    """"분류가 틀렸어요" ("해당 없음" 포함)."""
    NOT_SIMILAR = "NotSimilar"
    """"이건 비슷하지 않아요"."""
    NOT_TECHNOLOGY = "NotTechnology"
    """"이건 기술이 아니에요"."""
    WRONGLY_MERGED = "WronglyMerged"
    """"다른 기술이 하나로 합쳐졌어요". 뗄 이름이 없으면 ``other_*``가 비어 있다."""
    MIXED_EVENT = "MixedEvent"
    """"이 사건에 다른 소식이 섞였어요"."""


class ClassificationReport(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """신고 한 건."""

    __tablename__ = "classification_reports"
    __table_args__ = (
        # 대상이 지워지면 FK가 NULL이 되므로 "비어 있지 않다"는 걸 수 없다. 엉뚱한 쪽이
        # 채워지는 것만 막는다.
        CheckConstraint(
            "CASE WHEN kind = 'MixedEvent' "
            "THEN entity_id IS NULL AND other_entity_id IS NULL AND other_name IS NULL "
            "ELSE event_id IS NULL END",
            name="ck_classification_reports_target",
        ),
        Index(
            "uq_classification_reports_open_mixed_event",
            "event_id",
            unique=True,
            postgresql_where=text("kind = 'MixedEvent' AND reverted_at IS NULL"),
        ),
    )

    kind: Mapped[ReportKind] = mapped_column(
        Enum(
            ReportKind,
            name="classification_report_kind",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
        ),
        nullable=False,
    )
    entity_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entities.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    other_entity_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entities.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    event_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tech_events.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    # 신고할 때의 이름 또는 사건 제목. 대상이 지워진 뒤에는 이것만 남는다.
    # 길이는 entities.name · tech_events.title과 같다.
    target_name: Mapped[str] = mapped_column(String(500), nullable=False)
    other_name: Mapped[str | None] = mapped_column(String(500), nullable=True)
    before: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    after: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    reported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    # NULL = 유효한 신고. 되돌리면 시각을 채운다.
    reverted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    def __repr__(self) -> str:
        return (
            f"<ClassificationReport(kind={self.kind}, target={self.target_name!r}, "
            f"reverted_at={self.reverted_at})>"
        )
