"""이어진 사건 관계와 그 판정 기록 (ARG-340, 상위 ARG-247).

사건 쌍 하나당 한 행이다. 이어졌다는 판정(``Follows``)뿐 아니라 이어지지 않았다는
판정(``NotFollows``)도 같은 표에 남긴다 — 그래야 같은 쌍을 다음 실행에서 다시 묻지
않는다. 화면(ARG-248)은 ``Follows`` 행만 읽는다.

* **방향**: ``from_event_id``가 시간상 이른 사건, ``to_event_id``가 늦은 사건이다.
  쓰는 쪽이 항상 이른 쪽 → 늦은 쪽으로만 저장해 순환을 막는다. DB는 다른 행의
  ``occurred_at``을 볼 수 없어서 이 순서는 제약으로 걸지 않는다(쓰는 쪽 책임).
* **쌍당 한 줄**: ``(from_event_id, to_event_id)`` UNIQUE. 다시 판정하면 그 줄을
  바꿔 쓴다(판정 이력은 쌓지 않는다).
* **다시 물을지**: ``model`` · ``prompt_version`` · ``input_sha``(두 사건 소속 문서
  목록의 해시)가 지금 값과 같으면 다시 묻지 않는다. 하나라도 다르면 다시 묻는다.
* **삭제**: 두 FK 모두 CASCADE — 사건 행이 지워지면 그 사건이 낀 관계도 지워진다.
  RESTRICT는 ``tech_events.merged_into_id`` 하나뿐이라는 프로젝트 규칙을 따른다.
  합쳐지거나 갈라진 사건이 낀 관계는 교정 뒤 정리 단계가 직접 지운다 — 툼스톤은
  행을 지우지 않으므로 CASCADE가 대신해 주지 않는다.

``TechEvent``에는 관계(relationship)를 달지 않는다. 그래야 이 표가 아직 없는 DB에서도
사건을 읽고 고치는 기존 코드가 이 표를 건드리지 않는다.
"""

from __future__ import annotations

import enum
import uuid

from sqlalchemy import CheckConstraint, Enum, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from argos.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class RelationVerdict(str, enum.Enum):
    """사건 쌍 판정. 관계 종류는 ``Follows`` 하나뿐이다(원인·결과·반박으로 나누지 않는다)."""

    FOLLOWS = "Follows"
    """늦은 사건이 이른 사건에서 이어진다."""
    NOT_FOLLOWS = "NotFollows"
    """물어봤지만 이어지지 않았다. 다시 묻지 않으려고 남긴다."""


class EventRelation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """사건 쌍 하나의 관계 판정 — 이른 사건 → 늦은 사건."""

    __tablename__ = "event_relations"
    __table_args__ = (
        UniqueConstraint(
            "from_event_id", "to_event_id", name="uq_event_relations_from_to"
        ),
        CheckConstraint(
            "from_event_id <> to_event_id", name="ck_event_relations_not_self"
        ),
    )

    from_event_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tech_events.id", ondelete="CASCADE"),
        nullable=False,
    )
    # (from, to) UNIQUE 인덱스가 from 쪽 조회를 맡으므로 to 쪽에만 따로 인덱스를 둔다.
    to_event_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tech_events.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    verdict: Mapped[RelationVerdict] = mapped_column(
        Enum(
            RelationVerdict,
            name="event_relation_verdict",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
        ),
        nullable=False,
    )
    # 모델이 남긴 근거 문장. 모델이 근거 없이 답하면 비어 있을 수 있다.
    reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    # ── 다시 물을지 정하는 세 값 (ARG-343) ──
    model: Mapped[str] = mapped_column(String(100), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(32), nullable=False)
    # 두 사건 소속 문서 목록의 해시(hex). sha256까지 담을 수 있게 64자.
    input_sha: Mapped[str] = mapped_column(String(64), nullable=False)

    def __repr__(self) -> str:
        return (
            f"<EventRelation(from={self.from_event_id}, to={self.to_event_id}, "
            f"verdict={self.verdict})>"
        )
