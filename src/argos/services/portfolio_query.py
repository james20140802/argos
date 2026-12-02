"""Keep 포트폴리오 조회 (`argos portfolio`)."""

from __future__ import annotations

from typing import Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from argos.models.tech_item import CategoryType, TechItem
from argos.models.user_asset import AssetStatus, UserAsset


async def fetch_user_portfolio(
    session: AsyncSession,
    *,
    category: CategoryType | None = None,
    sort_by: Literal["date", "trust"] = "date",
) -> list[tuple[UserAsset, TechItem]]:
    stmt = (
        select(UserAsset, TechItem)
        .join(TechItem, UserAsset.tech_id == TechItem.id)
        .where(UserAsset.status == AssetStatus.KEEP)
    )
    if category is not None:
        stmt = stmt.where(TechItem.category == category)
    if sort_by == "trust":
        stmt = stmt.order_by(
            TechItem.trust_score.desc().nulls_last(),
            UserAsset.updated_at.desc(),
        )
    else:
        stmt = stmt.order_by(UserAsset.updated_at.desc())
    rows = await session.execute(stmt)
    return [(row[0], row[1]) for row in rows.all()]
