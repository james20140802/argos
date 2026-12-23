"""이어진 사건 후보 선별 규칙 (ARG-341). 순수 함수만 — DB 없음."""
from __future__ import annotations

import random
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from argos.brain.event_scoring import cosine_similarity
from argos.brain.event_relation_candidates import (
    EventFeatures,
    centroid,
    eligible_pairs,
    in_band,
)

BASE = datetime(2026, 9, 1, tzinfo=timezone.utc)


def _event(n, days=0.0, names=("gpt-5",), vector=(1.0, 0.0), hours=0.0):
    return EventFeatures(
        event_id=uuid.UUID(int=n),
        title=f"event {n}",
        occurred_at=BASE + timedelta(days=days, hours=hours),
        names=frozenset(names),
        centroid=vector,
    )


def _pairs(events):
    return eligible_pairs(events, min_gap_days=1.0, lookback_days=90.0)


def test_centroid_normalizes_then_averages():
    assert centroid([(2, 0), (0, 5)]) == pytest.approx((0.5, 0.5))
    assert centroid([None, (0, 0)]) is None
    assert centroid([]) is None


def test_centroid_accepts_array_values():
    # pgvector는 numpy 배열을 돌려준다 — 참/거짓 검사에 걸리면 안 된다.
    np = pytest.importorskip("numpy")
    result = centroid([np.array([3.0, 0.0]), np.array([], dtype=float)])
    assert result == pytest.approx((1.0, 0.0))
    assert all(type(value) is float for value in result)


def test_pair_needs_a_shared_name():
    assert _pairs([_event(1, 0, names=("a",)), _event(2, 5, names=("b",))]) == []


def test_shared_names_are_reported():
    (pair,) = _pairs([_event(1, 0, names=("a", "b")), _event(2, 5, names=("b", "c"))])
    assert pair.shared_names == frozenset({"b"})


def test_a_pair_sharing_two_names_appears_once():
    pairs = _pairs([_event(1, 0, names=("a", "b")), _event(2, 5, names=("a", "b"))])
    assert len(pairs) == 1


def test_gap_under_one_day_is_excluded():
    assert _pairs([_event(1), _event(2, hours=23)]) == []
    assert len(_pairs([_event(1), _event(2, days=1)])) == 1


def test_pair_older_than_lookback_is_excluded():
    assert _pairs([_event(1), _event(2, days=91)]) == []
    assert len(_pairs([_event(1), _event(2, days=90)])) == 1


def test_event_without_names_or_centroid_is_never_a_candidate():
    events = [
        _event(1, 0),
        _event(2, 5, names=()),
        _event(3, 10, vector=None),
    ]
    assert _pairs(events) == []


def test_pair_direction_is_earlier_to_later():
    early, late = _event(2, 0), _event(1, 5)
    for events in ([early, late], [late, early]):
        (pair,) = _pairs(events)
        assert pair.earlier == early
        assert pair.later == late


def test_naive_and_aware_datetimes_do_not_crash():
    # naive 시각은 store가 UTC로 정규화해 넘긴다(store 테스트). 여기서는
    # 서로 다른 시간대의 aware 값이 섞여도 비교가 되는지만 본다.
    kst = timezone(timedelta(hours=9))
    late = EventFeatures(
        event_id=uuid.UUID(int=2),
        title=None,
        occurred_at=(BASE + timedelta(days=2)).astimezone(kst),
        names=frozenset({"gpt-5"}),
        centroid=(1.0, 0.0),
    )
    (pair,) = _pairs([late, _event(1)])
    assert pair.later == late


def test_order_is_deterministic():
    events = [
        _event(n, days=n % 4 * 3, vector=(1.0, (n % 3) / 2)) for n in range(1, 13)
    ]
    shuffled = list(events)
    random.Random(7).shuffle(shuffled)

    first = _pairs(events)
    assert first == _pairs(shuffled)
    keys = [
        (-p.later.occurred_at.timestamp(), -p.similarity, p.earlier.event_id, p.later.event_id)
        for p in first
    ]
    assert keys == sorted(keys)


def test_in_band_is_inclusive_on_both_ends():
    events = [
        _event(1, 0, vector=(1.0, 0.0)),
        _event(2, 5, names=("gpt-5", "x"), vector=(1.0, 0.0)),
        _event(3, 10, vector=(1.0, 2.0)),
        _event(4, 15, vector=(0.0, 1.0)),
    ]
    pairs = _pairs(events)
    values = sorted({p.similarity for p in pairs})
    assert len(values) >= 4  # 0, 0.447, 0.894, 1 — 양끝 밖에 값이 있어야 한다
    low, high = values[1], values[-2]

    selected = in_band(pairs, similarity_min=low, similarity_max=high)

    assert {p.similarity for p in selected} == {v for v in values if low <= v <= high}
    assert low in {p.similarity for p in selected}
    assert high in {p.similarity for p in selected}
    assert selected == [p for p in pairs if low <= p.similarity <= high]  # 순서 유지


def test_similarity_has_no_time_term():
    near = _pairs([_event(1, 0), _event(2, 2, vector=(1.0, 1.0))])
    far = _pairs([_event(1, 0), _event(2, 80, vector=(1.0, 1.0))])
    assert near[0].similarity == far[0].similarity


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((1.0, 2.0, 3.0), (3.0, 2.0, 1.0)),
        ((0.3, -0.7, 0.2), (0.3, -0.7, 0.2)),
        ((1.0, 0.0), (-1.0, 0.0)),  # 음수 코사인은 0으로 자른다
        ((0.0, 0.0), (1.0, 0.0)),  # 영벡터
        ((1.0, 0.0), (1.0, 0.0, 0.0)),  # 차원 불일치
        ((5.0, 1e-3), (4.0, 7.0)),  # 정규화되지 않은 중심
    ],
)
def test_pair_similarity_matches_cosine_similarity(left, right):
    (pair,) = _pairs([_event(1, 0, vector=left), _event(2, 5, vector=right)])
    assert pair.similarity == pytest.approx(cosine_similarity(left, right), abs=1e-9)
    assert 0.0 <= pair.similarity <= 1.0
