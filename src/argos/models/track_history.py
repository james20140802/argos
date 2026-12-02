import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from argos.models.base import Base, UUIDPrimaryKeyMixin

# ``track_history.changed_to`` 에 남은 옛 알림 표식. 계승·유사 신호 알림은
# Slack 과 함께 사라졌지만(ARG-322) 이미 쌓인 기록은 웹 타임라인이 그대로 보여 준다.
# 계승 알림: changed_from = str(successor_id)
SUCCESSION_ALERTED = "succession_alerted"
# 유사 신호 알림: changed_from = str(new_item_id)
SIGNAL_MATCHED = "signal_matched"


class TrackHistory(UUIDPrimaryKeyMixin, Base):
    """user_assets의 상태 변경 이력을 기록하는 로그 테이블."""

    __tablename__ = "track_history"

    user_asset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("user_assets.id", ondelete="CASCADE"),
        nullable=False,
    )
    changed_from: Mapped[str] = mapped_column(String(50), nullable=False)
    changed_to: Mapped[str] = mapped_column(String(50), nullable=False)
    changed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    user_asset = relationship("UserAsset", back_populates="history")

    def __repr__(self) -> str:
        return (
            f"<TrackHistory({self.changed_from} -> {self.changed_to} "
            f"at {self.changed_at})>"
        )
