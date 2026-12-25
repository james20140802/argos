"""사람이 끊은 이름 쌍 (ARG-345, 상위 ARG-317).

"이 두 이름은 비슷하지 않다"(``NotSimilar``)와 "이 두 이름은 같은 기술이 아니다"
(``NotAlias``)를 기억한다. 화면 조회(ARG-347)와 자동 이름 합치기(ARG-349)가 읽고,
자동 처리는 이 표에 쓰지 않는다.

* **순서 없는 쌍**: 작은 id를 ``low_entity_id``, 큰 id를 ``high_entity_id``에 넣어 쌍마다
  한 행만 둔다(CHECK). 그래서 숨김이 양방향이고, 이름 합치기에서 대표가 바뀌어도 같은
  쌍으로 걸린다. Python ``uuid.UUID``의 대소 비교와 Postgres ``uuid``의 순서는 같다.
* **그 쌍만 막는다**: ``NotAlias``는 떼어낸 이름과 원래 대표 이름 사이만 막는다. 제3의
  이름과 합쳐지는 것은 막지 않는다 (2026-12-25 결정).
* **되돌리기**는 행을 지운다. 신고 이력은 ``classification_reports``에 남는다.
* 이름 행이 지워지면 끊은 쌍도 뜻이 없으므로 CASCADE로 함께 지워진다.
"""

from __future__ import annotations

import enum
import uuid

from sqlalchemy import CheckConstraint, Enum, ForeignKey, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from argos.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class PairBlockKind(str, enum.Enum):
    """무엇을 끊었나."""

    NOT_SIMILAR = "NotSimilar"
    """비슷한 역할로 보여 주지 않는다. 갈래는 그대로다."""
    NOT_ALIAS = "NotAlias"
    """한 기술의 다른 이름으로 자동으로 합치지 않는다."""


class EntityPairBlock(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """끊은 쌍 하나."""

    __tablename__ = "entity_pair_blocks"
    __table_args__ = (
        UniqueConstraint(
            "low_entity_id", "high_entity_id", "kind", name="uq_entity_pair_blocks_pair_kind"
        ),
        # 자기 자신과의 쌍도 함께 막는다.
        CheckConstraint("low_entity_id < high_entity_id", name="ck_entity_pair_blocks_ordered"),
    )

    kind: Mapped[PairBlockKind] = mapped_column(
        Enum(
            PairBlockKind,
            name="entity_pair_block_kind",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
        ),
        nullable=False,
    )
    # UNIQUE 인덱스가 low 쪽 조회를 맡으므로 high 쪽에만 따로 인덱스를 둔다.
    low_entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entities.id", ondelete="CASCADE"),
        nullable=False,
    )
    high_entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entities.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    def __repr__(self) -> str:
        return (
            f"<EntityPairBlock(kind={self.kind}, low={self.low_entity_id}, "
            f"high={self.high_entity_id})>"
        )
