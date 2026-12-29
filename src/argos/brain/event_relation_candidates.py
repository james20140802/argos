"""이어진 사건 후보를 코드로 고른다 — ARG-341.

순수 함수만 둔다(DB 읽기는 ``event_relation_store``). 후보의 조건은 셋이다:
이름이 하나 이상 겹친다, 시간 순서가 분명하다(최소 간격 이상, 조회 창 이내),
두 사건에 중심 임베딩이 있다. 유사도 구간은 따로 거른다(``in_band``) — 보고가
구간 밖 분포까지 보여 줘야 구간을 정할 수 있다.

유사도는 중심끼리의 순수 코사인이다. 낮 배정의 ``edge_weight``(네 항 가중
평균)와 척도가 다르므로 ``join_threshold``와 비교하지 않는다.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from operator import mul
from typing import Iterable, Sequence


@dataclass(frozen=True)
class EventFeatures:
    event_id: uuid.UUID
    title: str | None
    occurred_at: datetime  # tz-aware (naive 입력은 UTC로 정규화해 담는다)
    names: frozenset[str]  # 흔한 이름을 거르고 별칭을 대표로 접은 정규형 키
    centroid: tuple[float, ...] | None  # 임베딩 있는 소속 문서가 없으면 None


@dataclass(frozen=True)
class RelationPair:
    earlier: EventFeatures
    later: EventFeatures
    similarity: float
    shared_names: frozenset[str]


def centroid(
    embeddings: Iterable[Sequence[float] | None],
) -> tuple[float, ...] | None:
    """L2 정규화한 문서 임베딩의 성분별 평균. 쓸 벡터가 없으면 None."""
    units: list[list[float]] = []
    for embedding in embeddings:
        # pgvector는 numpy 배열을 돌려주므로 `if not embedding`을 쓸 수 없다.
        if embedding is None or len(embedding) == 0:
            continue
        values = [float(value) for value in embedding]
        norm = sum(value * value for value in values) ** 0.5
        if norm == 0.0:
            continue
        units.append([value / norm for value in values])
    if not units:
        return None
    return tuple(sum(column) / len(units) for column in zip(*units))


def _unit(vector: tuple[float, ...]) -> tuple[float, ...] | None:
    norm = sum(value * value for value in vector) ** 0.5
    if norm == 0.0:
        return None
    return tuple(value / norm for value in vector)


def _unit_similarity(
    left: tuple[float, ...] | None, right: tuple[float, ...] | None
) -> float:
    """단위 벡터끼리의 내적. ``event_scoring.cosine_similarity``와 같은 값·같은 자르기."""
    if left is None or right is None or len(left) != len(right):
        return 0.0
    return max(0.0, min(1.0, sum(map(mul, left, right))))


def eligible_pairs(
    events: Sequence[EventFeatures], *, min_gap_days: float, lookback_days: float
) -> list[RelationPair]:
    """이름·시간 조건을 넘긴 (이른 사건 → 늦은 사건) 쌍. 유사도로는 거르지 않는다.

    정렬은 (늦은 사건 최신순, 유사도 높은순, 두 id)로 결정적이다.
    """
    min_gap = timedelta(days=min_gap_days)
    lookback = timedelta(days=lookback_days)
    ordered = sorted(
        (event for event in events if event.names and event.centroid),
        key=lambda event: (event.occurred_at, event.event_id),
    )

    # 쌍마다 노름을 다시 구하지 않도록 중심은 사건당 한 번만 정규화한다.
    units = [_unit(event.centroid) for event in ordered]

    # 이름 → 사건 역색인. 전 조합을 돌지 않고 이름이 겹치는 쌍만 만든다.
    by_name: dict[str, list[int]] = {}
    pairs: list[RelationPair] = []
    for later_index, later in enumerate(ordered):
        earlier_indexes: set[int] = set()
        for name in later.names:
            earlier_indexes.update(by_name.get(name, ()))
            by_name.setdefault(name, []).append(later_index)
        for earlier_index in earlier_indexes:
            earlier = ordered[earlier_index]
            gap = later.occurred_at - earlier.occurred_at
            if gap < min_gap or gap > lookback:
                continue
            pairs.append(
                RelationPair(
                    earlier=earlier,
                    later=later,
                    similarity=_unit_similarity(
                        units[earlier_index], units[later_index]
                    ),
                    shared_names=earlier.names & later.names,
                )
            )

    pairs.sort(key=lambda pair: (pair.earlier.event_id, pair.later.event_id))
    pairs.sort(key=lambda pair: pair.similarity, reverse=True)
    pairs.sort(key=lambda pair: pair.later.occurred_at, reverse=True)
    return pairs


def in_band(
    pairs: Sequence[RelationPair], *, similarity_min: float, similarity_max: float
) -> list[RelationPair]:
    """구간(양끝 포함)에 드는 쌍. 입력 순서를 유지한다."""
    return [
        pair for pair in pairs if similarity_min <= pair.similarity <= similarity_max
    ]
