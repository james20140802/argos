"""이어진 사건 후보 보고 — ARG-341. 순수: 보고 조립과 텍스트 출력.

소유자가 유사도 구간을 정하려고 읽는 보고다. 그래서 구간 밖 쌍까지 분포에 넣고,
높낮이 칸마다 제목 예시를 함께 보여 준다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from argos.brain.event_relation_candidates import (
    EventFeatures,
    RelationPair,
    eligible_pairs,
    in_band,
)
from argos.config import EventDetectionConfig

_QUANTILES = (
    ("min", 0.0),
    ("p10", 0.10),
    ("p25", 0.25),
    ("p50", 0.50),
    ("p75", 0.75),
    ("p90", 0.90),
    ("max", 1.0),
)
_BUCKET_COUNT = 10


@dataclass(frozen=True)
class RelationReport:
    live_events: int
    events_with_names: int
    events_with_centroid: int
    pairs: tuple[RelationPair, ...]
    in_band_count: int
    quantiles: tuple[tuple[str, float], ...]  # 쌍 0건이면 빈 튜플
    buckets: tuple[tuple[float, float, int], ...]  # (lo, hi, count), 1.0은 마지막 칸
    examples: tuple[tuple[float, float, tuple[RelationPair, ...]], ...]  # 빈 칸 생략
    similarity_min: float
    similarity_max: float
    lookback_days: float
    min_gap_days: float


def _quantile(ordered: Sequence[float], fraction: float) -> float:
    """정렬된 값의 선형 보간 분위수."""
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _bucket_index(similarity: float) -> int:
    for index in range(_BUCKET_COUNT - 1, 0, -1):
        if similarity >= index / _BUCKET_COUNT:
            return index
    return 0


def build_report(
    events: Sequence[EventFeatures],
    config: EventDetectionConfig,
    *,
    examples_per_bucket: int = 3,
) -> RelationReport:
    pairs = eligible_pairs(
        events,
        min_gap_days=config.relation_min_gap_days,
        lookback_days=config.relation_lookback_days,
    )
    selected = in_band(
        pairs,
        similarity_min=config.relation_similarity_min,
        similarity_max=config.relation_similarity_max,
    )
    ordered = sorted(pair.similarity for pair in pairs)
    quantiles = tuple(
        (label, _quantile(ordered, fraction)) for label, fraction in _QUANTILES
    ) if ordered else ()

    grouped: list[list[RelationPair]] = [[] for _ in range(_BUCKET_COUNT)]
    for pair in pairs:
        grouped[_bucket_index(pair.similarity)].append(pair)
    bounds = [
        (index / _BUCKET_COUNT, (index + 1) / _BUCKET_COUNT)
        for index in range(_BUCKET_COUNT)
    ]
    examples = tuple(
        (
            lo,
            hi,
            # sorted는 안정적이라 동점은 eligible_pairs의 결정적 순서를 따른다.
            tuple(
                sorted(group, key=lambda pair: pair.similarity, reverse=True)[
                    :examples_per_bucket
                ]
            ),
        )
        for (lo, hi), group in zip(bounds, grouped)
        if group and examples_per_bucket > 0
    )

    return RelationReport(
        live_events=len(events),
        events_with_names=sum(1 for event in events if event.names),
        events_with_centroid=sum(1 for event in events if event.centroid),
        pairs=tuple(pairs),
        in_band_count=len(selected),
        quantiles=quantiles,
        buckets=tuple(
            (lo, hi, len(group)) for (lo, hi), group in zip(bounds, grouped)
        ),
        examples=examples,
        similarity_min=config.relation_similarity_min,
        similarity_max=config.relation_similarity_max,
        lookback_days=config.relation_lookback_days,
        min_gap_days=config.relation_min_gap_days,
    )


def _similarity_setting(value: float) -> str:
    """두 자리로 쓰되, 설정값이 더 정밀하면 반올림하지 않는다."""
    return f"{value:.2f}" if round(value, 2) == value else f"{value:g}"


def _title(title: str | None) -> str:
    # 제목에 줄바꿈이 있어도 예시는 한 줄이어야 한다.
    return " ".join((title or "").split()) or "(제목 없음)"


def _bucket_label(lo: float, hi: float) -> str:
    closing = "]" if hi >= 1.0 else ")"
    return f"[{lo:.1f}, {hi:.1f}{closing}"


def format_report(report: RelationReport) -> str:
    lines = [
        "relation-candidates (read-only)",
        "  설정: "
        f"relation_similarity_min={_similarity_setting(report.similarity_min)}  "
        f"relation_similarity_max={_similarity_setting(report.similarity_max)} "
        "(구간은 잠정값)",
        f"        relation_lookback_days={report.lookback_days:g}  "
        f"relation_min_gap_days={report.min_gap_days:g}",
        "",
        f"  살아 있는 사건: {report.live_events}",
        f"  이름이 있는 사건: {report.events_with_names}",
        f"  중심 임베딩이 있는 사건: {report.events_with_centroid}",
        f"  이름·시간 조건을 넘긴 쌍: {len(report.pairs)}",
        f"  현재 구간에 드는 쌍: {report.in_band_count}",
        "",
    ]
    if not report.pairs:
        lines.append("  후보 0건")
        return "\n".join(lines)

    lines.append(
        "  유사도 분위수: "
        + "  ".join(f"{label}={value:.3f}" for label, value in report.quantiles)
    )
    lines.append("")
    lines.append("  구간별 쌍 수:")
    lines.extend(
        f"    {_bucket_label(lo, hi)}  {count}" for lo, hi, count in report.buckets
    )
    if report.examples:
        lines.append("")
        lines.append("  칸별 예시 (유사도  이른 사건 → 늦은 사건):")
        for lo, hi, pairs in report.examples:
            lines.append(f"    {_bucket_label(lo, hi)}")
            lines.extend(
                f"      {pair.similarity:.3f}  {_title(pair.earlier.title)} → "
                f"{_title(pair.later.title)}"
                for pair in pairs
            )
    return "\n".join(lines)
