from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# RSS feed defaults — 5 AI-company mainstream blogs + 2 Reddit subs (Alpha)
_DEFAULT_RSS_FEEDS: list[dict[str, str]] = [
    {"url": "https://openai.com/blog/rss.xml", "category": "Mainstream"},
    {"url": "https://blog.google/technology/ai/rss/", "category": "Mainstream"},
    {"url": "https://ai.meta.com/blog/rss/", "category": "Mainstream"},
    {"url": "https://mistral.ai/rss", "category": "Mainstream"},
    {"url": "https://huggingface.co/blog/feed.xml", "category": "Mainstream"},
    {"url": "https://www.reddit.com/r/MachineLearning/.rss", "category": "Alpha"},
    {"url": "https://www.reddit.com/r/LocalLLaMA/.rss", "category": "Alpha"},
]

_DEFAULT_SPA_SOURCES: list[dict[str, Any]] = [
    {
        "listing_url": "https://www.anthropic.com/news",
        "category": "Mainstream",
        "link_pattern": r"^/news/[^/]+$",
        "base_url": "https://www.anthropic.com",
        "max_items": 10,
        "name": "anthropic",
    }
]

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-reuse-import]

logger = logging.getLogger(__name__)


def _resolve_env_file() -> Path | None:
    """Resolve the .env path without reading it yet.

    Resolution order:
    1. ``ARGOS_ENV_FILE`` environment variable (absolute escape hatch).
    2. XDG path (``${XDG_CONFIG_HOME:-~/.config}/argos/.env``) when it exists.
    3. Repo-root ``./.env`` (cwd-relative) when it exists — deprecated; emits
       a WARNING telling the user to run ``argos config migrate-env``.

    Returns ``None`` when no candidate file exists (pydantic-settings will then
    skip file loading and fall back to environment variables / defaults).
    """
    # 1. Explicit override — always wins, even if the path does not exist.
    env_file_override = os.environ.get("ARGOS_ENV_FILE")
    if env_file_override:
        return Path(env_file_override)

    # 2. XDG path.
    xdg = os.environ.get("XDG_CONFIG_HOME")
    xdg_base = Path(xdg) if xdg else Path.home() / ".config"
    xdg_path = xdg_base / "argos" / ".env"
    if xdg_path.exists():
        return xdg_path

    # 3. Deprecated cwd-relative .env (repo-root fallback).
    cwd_env = Path(".env")
    if cwd_env.exists():
        logger.warning(
            "Loading secrets from repo-root .env is deprecated — run "
            "`argos config migrate-env` to move it to %s",
            xdg_path,
        )
        return cwd_env

    return None


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=None,  # file resolution is handled in __init__
        env_file_encoding="utf-8",
        extra="ignore",
    )

    POSTGRES_USER: str = "argos"
    # Secret fields are SecretStr so repr/str/model_dump/tracebacks show
    # ``**********`` instead of the value. Call ``.get_secret_value()`` only at
    # the exact point the raw value is handed to a driver/SDK.
    POSTGRES_PASSWORD: SecretStr = SecretStr("argos_dev_password")
    POSTGRES_DB: str = "argos"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432

    # SLACK_BOT_TOKEN / SLACK_APP_TOKEN: Slack 지원 종료(ARG-322) 후에는 읽지 않는다.
    # 기존 .env 에 남아 있어도 extra="ignore" 로 무시된다 — 지우지 않는다.

    def __init__(self, **kwargs: Any) -> None:
        # When the caller explicitly passes ``_env_file`` (including
        # ``_env_file=None`` from tests), honour it without interference.
        if "_env_file" in kwargs:
            super().__init__(**kwargs)
            return
        super().__init__(_env_file=_resolve_env_file(), **kwargs)


class SlackConfig(BaseModel):
    """``[slack]`` 섹션. 이름은 역사적 흔적이다 — Slack 지원은 끝났고(ARG-322)
    여기 남은 것은 모델이 글을 쓰는 언어(``summary_language``) 하나다. 예전
    ``channel_id`` 가 config.toml 에 남아 있어도 무시된다."""

    summary_language: str = "Korean"


class BriefingConfig(BaseModel):
    time: str = "07:00"
    weekdays: list[str] = Field(
        default_factory=lambda: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        min_length=1,
    )
    # 아침 웹 푸시가 처음 보낼 때 거슬러 올라가는 날 수 (ARG-321).
    lookback_days: int = Field(default=7, ge=1)
    # Slack 브리핑 전용이던 limit_per_category / weekly_enabled / weekly_time /
    # weekly_weekday 는 ARG-322 로 사라졌다. 예전 config.toml 에 남아 있어도 무시된다.


class RunConfig(BaseModel):
    time: str = "06:00"
    daily_limit: int = Field(default=150, ge=0)


class CorrectionConfig(BaseModel):
    """하루 한 번 자동 교정 실행 (ARG-298, ``argos correct-events``)."""

    enabled: bool = True
    time: str = "03:00"


class InterestsConfig(BaseModel):
    topics: list[str] = []
    exclusions: list[str] = []


class OllamaConfig(BaseModel):
    host: str = "http://localhost:11434"
    model_triage: str = "qwen3:8b"
    model_deepdive: str = "qwen3:32b"


class LLMConfig(BaseModel):
    backend: Literal["ollama"] = "ollama"


class TriageConfig(BaseModel):
    preflight_filter: bool = True
    num_ctx: int = Field(default=2048, ge=512)


class GenealogistConfig(BaseModel):
    # ARG-323: article-to-article genealogy no longer runs in the pipeline.
    # min_db_items now only gates the similar-article search in the embed stage.
    min_db_items: int = Field(default=50, ge=0)
    # No longer read (ARG-323); kept so existing config files still load.
    trust_skip_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    # Model and context window for the (now disconnected) genealogist node.
    # pair_check and taxonomy_draft read ``model`` only to unload it before
    # loading their own model.
    # Defaults preserve the pre-ARG-91 behaviour (qwen3:32b, 3072 tokens).
    # Switch to qwen3:32b-q4_K_M + num_ctx=6144 once the benchmark in
    # docs/benchmarks/genealogist-quantized.md confirms acceptable quality.
    model: str = Field(default="qwen3:32b")
    num_ctx: int = Field(default=3072, ge=512)
    context_top_n: int = Field(default=3, ge=1, le=10)
    context_max_chars: int = Field(default=300, ge=50)
    embed_search_concurrency: int = Field(default=4, ge=1)


class DigestConfig(BaseModel):
    # ARG-173 상세 페이지 롱폼 다이제스트 노드. triage(8B)와 별개 모델.
    # config 필드로 두어 로컬 벤치 후 기본값 교체 가능(GenealogistConfig와 동일 관행).
    model: str = Field(default="qwen3:14b")
    num_ctx: int = Field(default=4096, ge=512)
    # 프롬프트에 넣는 raw_content 상한(문자). triage 2000자보다 크게.
    input_max_chars: int = Field(default=6000, ge=500)
    # 이 미만이면 롱폼을 만들지 않고 NULL(헛수고/환각 방지).
    min_content_chars: int = Field(default=1000, ge=0)
    # 생성 결과가 이 미만이면 버리고 NULL.
    min_output_chars: int = Field(default=150, ge=0)


class EventSummaryConfig(BaseModel):
    """ARG-310 사건 이름·요약 생성 모델과 입력 예산.

    ``num_ctx``는 고정값이다 — Ollama는 num_ctx가 바뀌면 모델을 재적재하고,
    KV 캐시 크기가 곧 메모리 상한이다. 입력을 이 안에 맞춘다
    (``brain/event_summary_input.py``).
    """

    model: str = Field(default="gemma4:26b")
    num_ctx: int = Field(default=16384, ge=2048)
    # 문서 1건 본문 상한(문자). 한 문서가 청크를 독식하지 못하게 한다.
    doc_max_chars: int = Field(default=6000, ge=200)
    # 실행 시간 상한용 안전 캡(최근 링크 순 유지).
    max_docs: int = Field(default=30, ge=1)
    # 토큰 수 추정(문자/토큰). 보수적으로 잡는다(실측 약 2.8).
    chars_per_tok: float = Field(default=2.5, gt=0)
    # ARG-308: 요약 + 소제목 상세(JSON)라 출력이 길어져 1024 -> 2048.
    output_reserve_tok: int = Field(default=2048, ge=128)
    timeout: float = Field(default=600, gt=0)
    temperature: float | None = Field(default=0.3)


class DeepAnalysisConfig(BaseModel):
    """ARG-335 사건 심층 분석. 비어 있는 값은 ``event_summary``의 같은 이름을 따른다."""

    model: str | None = None
    num_ctx: int | None = Field(default=None, ge=2048)
    timeout: float | None = Field(default=None, gt=0)
    output_reserve_tok: int | None = Field(default=None, ge=128)


@dataclass(frozen=True)
class ResolvedDeepAnalysis:
    model: str
    num_ctx: int
    timeout: float
    output_reserve_tok: int


class TaxonomyConfig(BaseModel):
    # ARG-311 역할 갈래 초안 생성(`argos taxonomy draft`) 전용 모델. 다른 모델과
    # 독립적으로 바꿀 수 있게 config 필드로 둔다(spike와 같은 기본값).
    model: str = Field(default="gemma4:26b")
    num_ctx: int = Field(default=16384, ge=512)
    # 초안 입력으로 쓰는 상위 엔티티 수(문서 수 기준).
    draft_limit: int = Field(default=60, ge=1, le=500)
    # --- ARG-313 자동 갈래 배정 (`argos taxonomy assign`, 하루 한 번 배치) ---
    assign_enabled: bool = True  # launchd com.argos.classify 등록 여부
    assign_time: str = "04:30"  # run/brief/correction과 겹치면 schedule install이 거부
    min_documents: int = Field(default=2, ge=1)  # 이보다 적은 문서에 나온 이름은 대상 아님
    # 하루 배치가 한 번에 설명·배정할 이름 수. new_name_share만큼은 새 이름·배정만 할 이름 몫.
    max_per_run: int = Field(default=200, ge=1)
    # 하루 배치의 시간 상한: 시작 후 max_run_minutes, 또는 다음 수집(run.time)의
    # stop_before_run_minutes 전 중 이른 때에 멈춘다(--all·--name은 상한 없음).
    max_run_minutes: int = Field(default=60, ge=1)
    stop_before_run_minutes: int = Field(default=15, ge=0)
    # 그 몫의 비율. 한쪽이 모자라면 남는 자리는 다른 쪽이 쓴다(0보다 크면 최소 1자리).
    new_name_share: float = Field(default=0.8, ge=0.0, le=1.0)
    min_sentences: int = Field(default=3, ge=1)  # 설명에 쓸 문장이 이보다 적으면 Insufficient
    # 다시 설명할 기준: 문서 수가 설명 당시의 refine_ratio배 이상이거나 +refine_add 이상.
    refine_ratio: float = Field(default=2.0, gt=1.0)
    refine_add: int = Field(default=5, ge=1)
    assign_rounds: int = Field(default=2, ge=1, le=3)  # 이웃 갈래가 바뀐 이름만 재질의
    # 본문에서 소문자로 쓰인 비율이 이보다 크면 "일반 낱말일 수 있다"는 힌트를 설명 프롬프트에
    # 붙인다(agent 0.88, code 0.75). 거르지는 않는다 — pgvector·uv처럼 소문자로 쓰는 기술도 있다.
    generic_lowercase_ratio: float = Field(default=0.6, ge=0.0, le=1.0)
    # 흔한 이름(event_detection.entity_common_doc_ratio) 중 이 글자 수 이하만 LLM 없이 거른다
    # (ai·api·llm). 긴 흔한 이름(codex·chatgpt)은 기술일 수 있어 LLM이 판정한다.
    common_short_max_chars: int = Field(default=3, ge=0)
    ner_min_mentions: int = Field(default=3, ge=1)  # spaCy 다수결에 필요한 라벨 수
    # 갈래 크기 제안(쓰기 없음): 아래 갈래가 이 수를 넘거나 전체 배정의 이 비율을 넘으면.
    split_suggest_size: int = Field(default=15, ge=2)
    split_suggest_ratio: float = Field(default=0.3, gt=0.0, le=1.0)
    # 기사에 걸린 github/huggingface 링크의 topic·pipeline_tag (이름 검색은 하지 않는다).
    external_enabled: bool = True
    external_max_requests: int = Field(default=40, ge=0)
    external_cache_ttl_days: float = Field(default=7.0, gt=0)


class RSSFeedConfig(BaseModel):
    url: str
    category: Literal["Mainstream", "Alpha"] = "Mainstream"


class RSSConfig(BaseModel):
    feeds: list[RSSFeedConfig] = Field(
        default_factory=lambda: [RSSFeedConfig(**f) for f in _DEFAULT_RSS_FEEDS]
    )


class SPASourceConfig(BaseModel):
    listing_url: str
    category: Literal["Mainstream", "Alpha"] = "Mainstream"
    link_pattern: str
    base_url: str
    max_items: int = Field(default=10, ge=1)
    name: str = ""


class SPAConfig(BaseModel):
    sources: list[SPASourceConfig] = Field(
        default_factory=lambda: [SPASourceConfig(**s) for s in _DEFAULT_SPA_SOURCES]
    )


class WebConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    launchd_enabled: bool = False


class TrustConfig(BaseModel):
    # ARG-206: deterministic trust synthesis. source_tiers maps a lower-cased,
    # www.-stripped domain (see argos.brain.trust.source_prior) to a tier;
    # unregistered domains fall back to "normal" (0.5).
    source_tiers: dict[str, str] = Field(
        default_factory=lambda: {
            "arxiv.org": "high", "github.com": "high",
            "openai.com": "high", "anthropic.com": "high",
            "ai.googleblog.com": "high", "huggingface.co": "high",
            # First-party official feeds also shipped in _DEFAULT_RSS_FEEDS —
            # their exact netlocs must be listed here or source_prior() falls
            # them back to "normal" (0.5), under-scoring first-party sources.
            "blog.google": "high", "ai.meta.com": "high", "mistral.ai": "high",
        }
    )
    weight_rubric: float = Field(default=0.6, ge=0.0)
    weight_prior: float = Field(default=0.2, ge=0.0)
    weight_corroboration: float = Field(default=0.2, ge=0.0)
    # T2 (corroboration pipeline) fields — pre-declared here so config
    # schema doesn't need another migration once T2 lands.
    corroboration_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    corroboration_lookback_days: int = Field(default=7, ge=1)


class FeedRankingConfig(BaseModel):
    # ARG-212: feed_score = weighted sum of recency decay, user-profile cosine
    # similarity, trust, and trending (corroboration reuse), plus a small
    # interest-topic bonus. Weights don't need to sum to 1.0 (interest_bonus
    # is an additive nudge, not a fifth weighted term).
    weight_recency: float = Field(default=0.35, ge=0.0)
    weight_profile: float = Field(default=0.35, ge=0.0)
    weight_trust: float = Field(default=0.15, ge=0.0)
    weight_trending: float = Field(default=0.15, ge=0.0)
    recency_half_life_hours: float = Field(default=48.0, ge=0.0)
    # Weight applied to the mean Pass(=Archived)-embedding when subtracting it
    # from the Keep-embedding mean to build the user profile vector.
    pass_weight: float = Field(default=0.3, ge=0.0)
    # Small additive bonus when title/summary matches an interests.topics term.
    interest_bonus: float = Field(default=0.05, ge=0.0)


class EventDetectionConfig(BaseModel):
    # ARG-249: 근접중복(SimHash)·고유명사 추출 임계값의 유일한 소유처.
    # 코드 상수로 두면 "판정 기준의 엄격함을 설정으로 조절할 수 있다"가 깨진다.
    # SimHash 64bit / 해밍 거리 <= 3 은 확정된 설계 결정(ARG-239)이다.
    simhash_hamming_max: int = Field(default=3, ge=0, le=64)
    # 문자 n-gram 폭. 실측상 4가 재배포본(제목 교체·문단 재배열)은 거리 1로,
    # 무관한 기사는 22로 벌려 놓는다. 3으로 좁히면 제목 교체가 거리 3이라
    # 컷에 딱 붙어 마진이 사라진다.
    simhash_shingle_size: int = Field(default=4, ge=1, le=10)
    # 후보 이름의 최대 단어 수 ("Claude Sonnet 5" = 3).
    entity_max_ngram: int = Field(default=4, ge=1, le=8)
    # 배치 내 문서빈도(DF) 컷. 배치가 entity_df_min_batch 미만이면
    # 비율 컷은 적용하지 않는다 — 문서 1건짜리 배치에서 전부 탈락하는 걸 막는다.
    entity_min_doc_count: int = Field(default=1, ge=1)
    entity_max_doc_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    entity_df_min_batch: int = Field(default=5, ge=1)
    # 저장된 이름 전체에서 이 비율을 넘는 문서에 붙은 이름은 흔한 말로 보고
    # 읽을 때 뺀다 (ARG-302). 분모는 이름이 1개 이상인 문서 수.
    entity_common_doc_ratio: float = Field(default=0.05, gt=0.0, le=1.0)
    # 이름 있는 문서가 이보다 적으면 빈도 통계를 못 믿어 흔한 이름을 걸지 않는다
    # (콜드스타트에서 비율만 보면 모든 이름이 흔한 말로 걸린다).
    entity_common_min_documents: int = Field(default=100, ge=1)
    # spaCy 보강(ARG-253)은 켜져 있어도 미설치면 조용히 건너뛴다.
    entity_spacy_enabled: bool = True
    # 열어 둘 파이프라인 이름. 코드에 박아 두면 다른 호환 모델을 설치해
    # 벤치마크해도 보조 경로가 조용히 꺼진 채로 돈다.
    entity_spacy_model: str = "en_core_web_sm"
    # ARG-264: 간선 가중치 네 항. 합이 1일 필요는 없다 — 판정 전에 합으로
    # 정규화하므로 join_threshold의 뜻("네 항의 가중 평균")이 유지된다.
    weight_cosine: float = Field(default=0.55, ge=0.0)
    weight_entity: float = Field(default=0.25, ge=0.0)
    weight_time: float = Field(default=0.15, ge=0.0)
    weight_keyword: float = Field(default=0.05, ge=0.0)
    # ARG-284/295/299: 같은 등록 도메인 글 쌍의 점수에서 빼는 값. 같은 출처 글은
    # 주제가 달라도 엔티티·시간·문체가 겹쳐 원래 점수가 높아 다른 사건이 한
    # 사건으로 묶인다. 낮 배정과 밤 재군집이 같은 edge_weight를 부르므로 칸은
    # 이 둘뿐이다(ARG-282: 낮/밤 별도 노브 금지). 근사 중복(코사인 >= 0.95)은
    # 면제된다. same_source_penalty 0.0이면 보정 없음.
    # 실제 감점 = same_source_penalty × min(1, 발행 간격(일) / same_source_gap_days).
    # 같은 회사의 같은 소식(발표 글 + 시스템 카드 등)은 거의 동시에 나오고, 서로
    # 다른 발표는 하루 이상 떨어져 나온다는 관찰에 기댄다. same_source_gap_days
    # 0.0이면 간격과 무관하게 전액 — ARG-284의 일괄 감점이다.
    # 일괄 감점은 쓰지 않는다(ARG-284): 낮 맞는 묶음 엄격 유지 41/45 이상을
    # 지키면 틀린 비율이 55.0% → 53.2%로 사실상 그대로였다.
    # 실측(2026-10-13, 코퍼스 1783건, 판정 128개, Claude 판정 기준(미검증)):
    # 0.03 / 0.5일에서 낮 틀린 비율 55.0% → 36.6%, 엄격 유지 45/45 → 43/45, 밤
    # 51.7% → 35.8%, 40/45 → 38/45, #21·#25 유지. 값은 판정 홀수 번 묶음만 보고
    # 골랐고, 짝수 번 묶음(채점 전용)에서 낮 56.0% → 35.3%. 표는 evals/README.md.
    same_source_penalty: float = Field(default=0.03, ge=0.0, le=1.0)
    same_source_gap_days: float = Field(default=0.5, ge=0.0)
    # ARG-303: 두 글 모두 이름이 entity_mismatch_min_names개 이상인데 하나도 겹치지
    # 않으면 점수에서 뺀다(근사 중복은 면제, 이름이 빈약한 글은 면제). 같은 출처
    # 감점과 독립이다. 낮·밤이 같은 edge_weight를 부르므로 칸은 이 둘뿐이다.
    # 실측(2026-10-17, --fill-names): min_names 2~3은 틀린 비율을 크게 줄이지만 #25
    # (밤은 #21도)와 엄격 유지를 깬다. 4부터 둘 다 지키고, penalty는 0.05 이상이면
    # 결과가 같았다. 최종 리뷰에서 제목 잡음을 고친 뒤 재측정하니 밤 #21이 0.05·0.03에서
    # 깨지고 0.08에서만 유지돼(고르기 몫 밤 엄격 22/23 → 23/23, 틀린 비율 동률) 0.08로
    # 올렸다. 표는 evals/README.md ARG-300.
    entity_mismatch_penalty: float = Field(default=0.08, ge=0.0, le=1.0)
    entity_mismatch_min_names: int = Field(default=4, ge=1)
    # 같은 사건의 근거로 치는 쌍 점수의 하한이자, 밤의 CPM 해상도 γ의 기본값.
    # 낮은 "이 값 이상인 이웃 점수의 합 > γ × 사건 크기"일 때만 기존 사건에
    # 붙인다 — 밤의 재군집과 같은 목적함수다(ARG-282, event_scoring docstring).
    join_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    # ARG-265: 후보 이웃을 찾는 시간 창(일)과 창 안에서 가져올 상위 K.
    # 창은 문서 발행 시각 앞뒤로 각각 window_days — 늦게 크롤된 과거 발행
    # 기사도 이미 저장된 더 최신 기사를 이웃으로 본다.
    # 실측(2026-08-23, 코퍼스 1071건): 7일 60건 / 14일 140건 / 30일 268건.
    # 창을 넓히면 **점수를 매길 후보 수**가 는다 — 이 값이 조절하는 건 그쪽이다.
    # 쿼리 비용 자체는 창과 거의 무관하다: 필터가 COALESCE(published_at,
    # created_at) 위에 걸려 ix_tech_items_published_at을 못 타고 매번 tech_items
    # 전수 순차 스캔이 돈다(2026-08-26, 1091건 기준 Rows Removed by Filter 979,
    # 7~8ms) — 비용은 코퍼스 전체 크기를 따라 자란다. COALESCE 표현식에 부분
    # 인덱스(WHERE embedding IS NOT NULL)를 걸면 정확한 정렬을 유지한 채 인덱스를
    # 다시 타게 되지만, 마이그레이션이 필요해 후속으로 미뤄 뒀다. ANN 인덱스를
    # 두지 않는 이유는 성능이 아니라 결정성이다 — event_candidates 모듈 docstring.
    window_days: float = Field(default=14.0, gt=0.0)
    # ARG-283: K는 "몇 명과 비교할지"라는 판정 기준이 아니라 **비용 상한**이다.
    # 묶을지 말지는 join_threshold 이상인 간선만 정한다. 그런데 CPM은 사건 안
    # 모든 쌍에 γ를 물리므로, K가 사건 크기보다 작으면 서로 똑같은 기사도 안
    # 본 쌍 몫의 대가만 떠안고 갈라진다(25일 때 동일 기사 50건 → 5조각).
    # 그래서 창 안 밀도(실측 평균 125건)보다 크게 둔다 — 평소엔 걸리지 않고,
    # 대형 사건이 몰린 날만 걸린다. 쌍 수는 여전히 문서 수 × K로 묶인다.
    # 실측(2026-10-05, 1,669건 전 이력): 25와 200의 간선·커뮤니티가 완전히
    # 같고, 재군집 시간만 5.2s → 12.7s(매일 도는 14일 기간은 그 1/40 수준).
    candidate_k: int = Field(default=200, ge=1)

    # ARG-279: 야간 재군집의 Leiden 노브. 간선 채택 컷은 여기 없다 — 낮 배정과
    # 같은 join_threshold를 그대로 쓰기 때문이다(밤 전용 기준을 만들면 매일 밤
    # 뒤집기만 반복된다).
    # ARG-282: 값만 같고 재는 것이 달랐던 비대칭(낮은 이웃 점수의 합, 밤은 쌍
    # 하나)은 낮을 밤의 CPM 이득으로 바꿔 없앴다. 이제 둘은 같은 τ 이상 간선과
    # 같은 γ로 같은 품질을 잰다.
    # CPM을 기본으로 두는 건 modularity의 resolution limit 때문이다: 작은
    # 사건들이 큰 덩어리에 삼켜지는 쪽으로 기울어, "약하게만 이어진 기사들이
    # 한 덩어리가 되지 않는다"는 기준과 정면으로 부딪친다. CPM은 해상도
    # 파라미터가 "이 밀도 이상이어야 한 덩어리"라는 절대 기준이라 그 편향이 없다.
    leiden_objective: Literal["cpm", "modularity"] = "cpm"
    # CPM 해상도 γ. **None(기본)은 "join_threshold를 따라간다"는 뜻이다.**
    # 간선 가중치가 join_threshold 이상만 남으므로, 같은 값을 해상도로 두면
    # "임계값을 겨우 넘긴 간선들만으로 이어진 묶음"은 뭉치는 이득이 없고
    # (CPM 품질 = 내부 가중치합 - γ × 쌍의 수), 그보다 확실히 진한 묶음만
    # 살아남는다. 사슬 저항과 정상 병합을 동시에 만족하는 자리다.
    # 예전에는 0.55를 **복사해** 박아 뒀는데, 그러면 프로즈로만 묶인 독립 필드
    # 둘이라 한쪽만 내렸을 때 조용히 어긋난다. 실측: join_threshold=0.35 /
    # γ=0.55면 채택된 간선(0.4498)이 전부 γ보다 낮아, "더 잘 묶이라고" 내린
    # 임계값이 오히려 한 사건 문서 넷을 넷으로 흩어 놓는다. 그래서 기본값을
    # None으로 바꿔 코드로 묶었다 — 조율용 명시 오버라이드는 그대로 남는다.
    # 실측(2026-09-10, A-B-C 사슬 간선 ≈0.60 / x-y-z 삼각형 간선 1.0, 0.05
    # 간격으로 스윕): γ <= 0.30에서는 사슬이 안 갈라지고(한 덩어리),
    # 0.35~0.95 구간에서 사슬은 갈라지면서 삼각형은 뭉친 채 유지되고, 1.0부터는
    # 삼각형마저 쪼개지기 시작한다. 즉 "둘 다 만족"하는 구간은 [0.35, 0.95]이고
    # 그 중앙은 ≈0.65다. join_threshold 기본값 0.55는 중앙은 아니지만 구간
    # 안쪽이라 양쪽으로 마진이 있다.
    # `leiden_objective="modularity"`에서는 CPM 노브가 아니므로 무시된다.
    leiden_resolution: float | None = Field(default=None, ge=0.0)
    # leidenalg는 내부적으로 난수를 쓴다. 시드를 고정하지 않으면 같은 입력에서
    # 실행마다 다른 파티션이 나와 "교정"이 아니라 소음이 된다.
    leiden_seed: int = Field(default=42, ge=0)
    # ARG-306: CPM이 낸 조각 중 출처가 둘 이상 섞이는 조각끼리, 모든 짝 평균
    # 점수가 join_threshold 이상이면 합친다(recluster_core 모듈 docstring).
    # γ = τ인 CPM은 짝마다 τ를 넘는 거의 완전 그래프만 남겨, 여러 사이트가 같은
    # 출시를 각자 다르게 쓴 사건(Kimi K3 출시 주간)을 갈랐다. 밤에만 쓰인다 —
    # 낮 배정은 문서를 하나씩 붙이므로 조각이 생기지 않는다. 끄면 예전 동작.
    cross_source_merge: bool = True

    # ARG-307: 점수가 경계에 있는 같은 사이트 짝에 로컬 LLM으로 "같은 발표인가"를
    # 묻는다(brain/pair_check). "다른 발표"라는 답만 간선을 지우고, "같은 발표"는
    # 아무것도 바꾸지 않는다. 점수 함수는 그대로라 낮·밤 원칙(ARG-282)은 유지된다.
    # 밤 교정(correct-events / recluster-events)에서만 돌고, 켜 둔 채 출하한다
    # (AC가 운영 밤 교정의 효과를 요구한다). Ollama가 안 닿으면 건너뛰고 교정은
    # 기능이 꺼진 것과 같게 진행한다.
    pair_check_enabled: bool = True
    # 물을 점수 구간은 [join_threshold, 이 값). 오병합 대부분(실측 20건 중 17건이
    # 같은 사이트)이 이 구간에 있다. 하한을 τ로 고정한 건 τ 미만 짝을 승격시키지
    # 않기 위해서다 — LLM은 간선을 지우기만 한다.
    pair_check_upper: float = Field(default=0.65, gt=0.0, le=1.0)
    # 같은 등록 도메인 짝만 묻는다. 다른 사이트의 짝(공식 발표 vs 벤치마크 분석,
    # 예: Kimi K3 #21)은 "다른 글"로 답하기 쉬워 정당한 묶음을 깰 위험이 크다.
    pair_check_same_source_only: bool = True
    # 질의 모델. 사건 요약 모델과 같은 계열을 쓰되 think는 끄고 호출한다. 배치가
    # 끝나면 내려(keep_alive 0) VRAM에 한 모델만 남기는 원칙을 지킨다.
    pair_check_model: str = "gemma4:26b"
    # 한 번 실행에서 LLM을 부르는 횟수 상한. 넘친 짝은 "미확인"으로 보고하고 다음
    # 밤에 처리한다. 전 기간 첫 실행은 CLI의 --pair-check-max-calls로 올린다.
    pair_check_max_calls: int = Field(default=300, ge=0)
    # 판단 캐시(JSONL) 경로. 비우면 ${XDG_STATE_HOME:-~/.local/state}/argos/pair_checks.jsonl.
    pair_check_cache_path: str = ""

    # ARG-341: 이어진 사건 후보 — 사건 중심 임베딩끼리의 코사인 구간과 시간 창.
    # 구간 두 값은 **잠정값** — 운영에서 `argos relation-candidates`를 돌려 정한다
    # (ARG-341). `join_threshold`와 척도가 다르다(네 항 가중 평균이 아니라 순수
    # 코사인이다) — 서로 비교하지 않는다.
    relation_similarity_min: float = Field(default=0.45, ge=0.0, le=1.0)
    relation_similarity_max: float = Field(default=0.80, ge=0.0, le=1.0)
    # 늦은 사건 기준으로 이 일수보다 오래된 사건은 후보가 아니다.
    relation_lookback_days: float = Field(default=90.0, gt=0.0)
    # 두 사건 시각 차이가 이 일수 미만이면 시간 순서가 분명하지 않다고 본다.
    relation_min_gap_days: float = Field(default=1.0, ge=0.0)
    # ARG-342: 교정 뒤 후보 쌍을 작은 모델에 묻는 단계. 구간이 잠정값이라 꺼 둔다.
    relation_judge_enabled: bool = False
    # 한 번 실행에서 묻는 쌍의 상한. 넘친 쌍은 다음 실행으로 넘긴다.
    relation_judge_max_pairs: int = Field(default=300, ge=0)

    @model_validator(mode="after")
    def _relation_band_is_ordered(self) -> "EventDetectionConfig":
        if self.relation_similarity_min > self.relation_similarity_max:
            raise ValueError(
                "relation_similarity_min은 relation_similarity_max보다 클 수 없다"
            )
        return self

    @property
    def effective_leiden_resolution(self) -> float:
        """실제로 CPM에 넘어가는 해상도 γ — 코어와 CLI 리포트의 **공용 한 자리**.

        `leiden_resolution`이 None이면 `join_threshold`를 따라가되,
        `MAX_TRACKING_LEIDEN_RESOLUTION`에서 멈춘다. 해석을 여기 한 곳에 두는
        이유는 리포트 때문이다: CLI가 `None`을 그대로 찍으면 사용자는 실제로
        어떤 γ로 돈 결과인지 알 수 없다.

        **왜 천장이 필요한가:** config가 `join_threshold=1.0`을 허용하는데
        (`le=1.0`), γ까지 1.0이면 가중치 1.0짜리 간선의 CPM 이득이 정확히 0이
        된다. 그리고 가중치 1.0은 이론값이 아니다 — `edge_weight`가 네 항의
        가중평균이라 **완전히 동일한 문서**(같은 기사를 두 소스에서 받은 흔한
        경우)에서 실제로 나온다. 이득이 0이면 Leiden은 붙일 이유가 없어 동일
        문서를 싱글턴으로 남기고, 재군집은 그걸 거짓 "가를 후보"로 올린다.
        실측(2026-09-11): 동일 문서 3개가 가중치 1.0 간선으로 전부 이어져
        있어도 γ=1.0이면 크기 [1,1,1], γ가 조금이라도 낮으면 [3].

        명시 오버라이드에는 천장을 걸지 않는다 — 그건 운영자가 직접 고른
        값이라 조용히 깎으면 조율 자체가 불가능해진다.

        `leiden_objective="modularity"`일 때는 CPM 파라미터가 아니라서 이 값이
        쓰이지 않는다.
        """
        if self.leiden_resolution is None:
            return min(self.join_threshold, MAX_TRACKING_LEIDEN_RESOLUTION)
        return self.leiden_resolution

    @property
    def assignment_resolution(self) -> float:
        """낮 배정의 CPM 이득에 쓰는 γ (ARG-282).

        CPM이면 밤과 같은 `effective_leiden_resolution`이다. modularity면 밤이
        `leiden_resolution`을 무시하므로 낮도 무시하고 `join_threshold`를
        따라간다 — 그러지 않으면 "무시된다"고 적힌 노브가 낮 배정만 바꾼다.
        modularity 이득 자체는 그래프 전체 차수 합이 있어야 계산되는데, 문서
        하나를 붙일지 정하는 낮에는 그게 없다. 그래서 이 모드의 낮은 기본 γ의
        CPM 이득으로 근사한다.
        """
        if self.leiden_objective == "cpm":
            return self.effective_leiden_resolution
        return min(self.join_threshold, MAX_TRACKING_LEIDEN_RESOLUTION)


MAX_TRACKING_LEIDEN_RESOLUTION = 0.99
"""`leiden_resolution=None`이 `join_threshold`를 따라갈 때의 천장.

간선 가중치의 상한이 1.0이므로 γ는 거기 못 미쳐야 최대 유사도 간선도 CPM
이득이 양수다. 0.99인 이유는 두 가지다: (1) 이득 0.01은 leidenalg가 병합을
포기하는 하한(실측 ~1e-7)보다 네 자릿수 여유가 있고, (2) 실측된 양호 구간
[0.35, 0.95] **바깥**이라 현실적인 설정은 이 천장에 닿지 않는다 — 클램프가
무는 구간은 join_threshold > 0.99뿐이다."""


class AliasConfig(BaseModel):
    # ARG-312 별칭 판정 문턱값(`argos alias-names`). 실측 사례(openai codex 9 /
    # claude opus 5 18 / code 0.75 / agent 0.88 ...)로 정한 값이 기본값이다.
    # 전부 "덜 합치는 쪽"으로 작용한다 — 올리면 덜 합치고 내리면 더 합친다.
    min_root_followers: int = Field(default=3, ge=1)  # "V X"(X도 이름) 꼴이 이만큼 있어야 V가 접두어 뿌리
    max_lowercase_ratio: float = Field(default=0.2, ge=0.0, le=1.0)  # B가 소문자로 쓰인 비율 상한
    min_literal_docs: int = Field(default=2, ge=1)  # "V B"를 그대로 쓴 문서 수 하한
    competitor_margin: float = Field(default=3.0, ge=1.0)  # 1위가 2위의 이 배수 이상
    min_single_word_length: int = Field(default=4, ge=1)  # 한 낱말 B 최소 글자 수(숫자를 품으면 예외)
    # 숫자 없는 한 낱말 B가 이 글자 수보다 짧으면(omni, opus) 소문자 비율 상한을 더 낮춘다.
    # 실측: omni 0.12(일반어, 막음) / opus 0.02 · duet 0.0(제품, 통과).
    short_word_length: int = Field(default=5, ge=1)
    max_short_word_lowercase_ratio: float = Field(default=0.05, ge=0.0, le=1.0)


class UserConfig(BaseModel):
    slack: SlackConfig = SlackConfig()
    briefing: BriefingConfig = BriefingConfig()
    run: RunConfig = RunConfig()
    interests: InterestsConfig = InterestsConfig()
    ollama: OllamaConfig = OllamaConfig()
    llm: LLMConfig = LLMConfig()
    triage: TriageConfig = TriageConfig()
    genealogist: GenealogistConfig = GenealogistConfig()
    digest: DigestConfig = DigestConfig()
    event_summary: EventSummaryConfig = Field(default_factory=EventSummaryConfig)
    deep_analysis: DeepAnalysisConfig = Field(default_factory=DeepAnalysisConfig)
    taxonomy: TaxonomyConfig = Field(default_factory=TaxonomyConfig)
    rss: RSSConfig = Field(default_factory=RSSConfig)
    spa: SPAConfig = Field(default_factory=SPAConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    # tracking.signal_similarity_threshold 는 Slack 유사 신호 알림 전용이었다(ARG-322).
    trust: TrustConfig = Field(default_factory=TrustConfig)
    feed_ranking: FeedRankingConfig = Field(default_factory=FeedRankingConfig)
    event_detection: EventDetectionConfig = Field(default_factory=EventDetectionConfig)
    correction: CorrectionConfig = Field(default_factory=CorrectionConfig)
    aliases: AliasConfig = Field(default_factory=AliasConfig)

    def deep_analysis_resolved(self) -> ResolvedDeepAnalysis:
        """심층 분석 설정에서 빈 값을 사건 요약 설정으로 채운다."""
        own, base = self.deep_analysis, self.event_summary
        return ResolvedDeepAnalysis(
            model=own.model or base.model,
            num_ctx=own.num_ctx if own.num_ctx is not None else base.num_ctx,
            timeout=own.timeout if own.timeout is not None else base.timeout,
            output_reserve_tok=(
                own.output_reserve_tok
                if own.output_reserve_tok is not None
                else base.output_reserve_tok
            ),
        )

    @classmethod
    def load(cls, path: Path | None = None) -> UserConfig:
        if path is None:
            path = Path.home() / ".config" / "argos" / "config.toml"
        try:
            with open(path, "rb") as f:
                data = tomllib.load(f)
            return cls.model_validate(data)
        except FileNotFoundError:
            return cls()
        except OSError as exc:
            logger.warning(
                "Could not read config file %s (%s); using defaults.", path, exc
            )
            return cls()
        except UnicodeDecodeError as exc:
            logger.warning(
                "Config file %s is not valid UTF-8 (%s); using defaults.", path, exc
            )
            return cls()
        except tomllib.TOMLDecodeError as exc:
            logger.warning(
                "Config file %s contains invalid TOML (%s); using defaults.", path, exc
            )
            return cls()
        except ValidationError as exc:
            logger.warning(
                "Config file %s failed schema validation (%s); using defaults.",
                path,
                exc,
            )
            return cls()

    @classmethod
    def load_strict(cls, *, path: Path) -> UserConfig:
        """Load ``path`` without the silent-fallback behavior of :meth:`load`.

        Unlike :meth:`load`, this re-raises:
          - :class:`FileNotFoundError` / :class:`OSError` when the file can't be read,
          - :class:`UnicodeDecodeError` when the file is not valid UTF-8,
          - :class:`tomllib.TOMLDecodeError` when the file isn't valid TOML,
          - :class:`pydantic.ValidationError` when the parsed payload fails schema.

        Callers (e.g. ``argos schedule install --config <path>``) use this so an
        explicit operator-supplied config doesn't silently fall back to defaults.
        """
        with open(path, "rb") as f:
            data = tomllib.load(f)
        return cls.model_validate(data)


class Settings:
    def __init__(self) -> None:
        self.secrets = Secrets()
        self.user = UserConfig.load()

    def __repr__(self) -> str:
        # Never include secrets (``self.secrets`` repr is already masked, but
        # keep this explicit so a future field can't leak via Settings repr).
        return f"Settings(secrets={self.secrets!r}, user=<UserConfig>)"

    __str__ = __repr__

    @property
    def database_url(self) -> str:
        """SQLAlchemy URL including the DB password — never log this value."""
        s = self.secrets
        return (
            f"postgresql+asyncpg://{quote(s.POSTGRES_USER, safe='')}"
            f":{quote(s.POSTGRES_PASSWORD.get_secret_value(), safe='')}"
            f"@{s.POSTGRES_HOST}:{s.POSTGRES_PORT}/{s.POSTGRES_DB}"
        )


settings = Settings()
