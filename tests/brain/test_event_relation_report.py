"""이어진 사건 후보 보고 (ARG-341). 순수 — DB 없음."""
from __future__ import annotations

import math
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from argos.brain.event_relation_candidates import EventFeatures
from argos.brain.event_relation_report import build_report, format_report
from argos.config import EventDetectionConfig

BASE = datetime(2026, 9, 1, tzinfo=timezone.utc)


def _event(n, days, similarity_to_x=1.0, names=("gpt-5",), title="default"):
    """중심 (1,0)과의 코사인이 `similarity_to_x`인 사건."""
    return EventFeatures(
        event_id=uuid.UUID(int=n),
        title=f"event {n}" if title == "default" else title,
        occurred_at=BASE + timedelta(days=days),
        names=frozenset(names),
        centroid=(similarity_to_x, math.sqrt(1 - similarity_to_x**2)),
    )


def _report(events, **kwargs):
    return build_report(events, EventDetectionConfig(), **kwargs)


def _four_events():
    return [
        _event(1, 0),
        _event(2, 3, 0.6),
        _event(3, 6, 0.0),
        _event(4, 9, names=()),
    ]


def test_counts():
    report = _report(_four_events())
    assert report.live_events == 4
    assert report.events_with_names == 3
    assert report.events_with_centroid == 4
    # (1,2)=0.6, (1,3)=0.0, (2,3)=0.8
    assert len(report.pairs) == 3
    assert report.in_band_count == 2


def test_quantiles_interpolate_between_pairs():
    quantiles = dict(_report(_four_events()).quantiles)
    assert list(quantiles) == ["min", "p10", "p25", "p50", "p75", "p90", "max"]
    assert quantiles["min"] == pytest.approx(0.0)
    assert quantiles["p25"] == pytest.approx(0.3)
    assert quantiles["p50"] == pytest.approx(0.6)
    assert quantiles["max"] == pytest.approx(0.8)


def test_buckets_cover_zero_to_one_and_sum_to_pair_count():
    report = _report(_four_events())
    assert len(report.buckets) == 10
    assert [(lo, hi) for lo, hi, _ in report.buckets] == [
        (i / 10, (i + 1) / 10) for i in range(10)
    ]
    assert sum(count for _, _, count in report.buckets) == len(report.pairs)


def test_similarity_one_lands_in_last_bucket():
    report = _report([_event(1, 0), _event(2, 3)])
    assert report.buckets[-1][2] == 1


def test_examples_are_capped_per_bucket_and_sorted():
    # 유사도 0.91 / 0.95 / 0.99가 모두 마지막 칸에 드는 쌍을 만든다.
    events = [_event(1, 0)] + [
        _event(n, n, value, names=(f"n{n}",))
        for n, value in ((2, 0.91), (3, 0.95), (4, 0.99))
    ]
    events[0] = _event(1, 0, names=("n2", "n3", "n4"))

    report = _report(events, examples_per_bucket=2)
    ((lo, hi, examples),) = report.examples  # 빈 칸은 생략
    assert (lo, hi) == (0.9, 1.0)
    assert [pair.similarity for pair in examples] == pytest.approx([0.99, 0.95])

    assert _report(events, examples_per_bucket=0).examples == ()


def test_empty_report_formats_without_error():
    report = _report([])
    assert report.pairs == ()
    assert report.quantiles == ()
    text = format_report(report)
    assert "relation-candidates (read-only)" in text
    assert "후보 0건" in text
    (line,) = [row for row in text.splitlines() if "살아 있는 사건" in row]
    assert "0" in line


def test_format_reports_counts():
    lines = format_report(_report(_four_events())).splitlines()

    def _line(token):
        (line,) = [row for row in lines if token in row]
        return line

    assert _line("살아 있는 사건").endswith("4")
    assert _line("이름·시간 조건을 넘긴 쌍").endswith("3")
    assert _line("현재 구간에 드는 쌍").endswith("2")
    assert sum(1 for row in lines if row.lstrip().startswith("[0.")) >= 10


def test_format_includes_settings_and_provisional_marker():
    text = format_report(_report([]))
    for token in (
        "relation_similarity_min=0.45",
        "relation_similarity_max=0.80",
        "relation_lookback_days=90",
        "relation_min_gap_days=1",
        "잠정",
    ):
        assert token in text


def test_format_does_not_round_away_configured_values():
    config = EventDetectionConfig(relation_similarity_min=0.455)
    assert "relation_similarity_min=0.455" in format_report(build_report([], config))


def test_format_shows_example_titles():
    text = format_report(
        _report([_event(1, 0, title="첫 발표"), _event(2, 3, title=None)])
    )
    (line,) = [row for row in text.splitlines() if "→" in row and "첫 발표" in row]
    assert line.strip() == "1.000  첫 발표 → (제목 없음)"
    assert "후보 0건" not in text
