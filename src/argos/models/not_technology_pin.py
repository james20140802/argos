"""사람이 "기술 아님"으로 고정한 이름 (ARG-345, 상위 ARG-317).

행이 있으면 그 이름은 기술이 아니다. 자동 설명·판정·배정은 이 이름의 판정을 다시 쓰지
않는다(ARG-348). 되돌리면 행을 지우고, 직전 판정·설명·갈래는 신고 기록의 ``before``에서
복원한다.

``technology_profiles``에 칸을 더하지 않고 표를 따로 둔다. 칸을 더하면 마이그레이션을
아직 적용하지 않은 DB에서 그 표를 읽는 기존 화면과 밤 처리가 모두 실패한다. 판정
행이 없는 이름도 고정할 수 있어야 하는 점도 있다.
"""

from __future__ import annotations

import uuid

from sqlalchemy import ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from argos.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class NotTechnologyPin(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """이름 하나의 "기술 아님" 고정."""

    __tablename__ = "not_technology_pins"

    entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entities.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )

    def __repr__(self) -> str:
        return f"<NotTechnologyPin(entity_id={self.entity_id})>"
