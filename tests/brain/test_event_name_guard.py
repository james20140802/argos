"""ARG-308: 회사·제품 이름이 영어 원문 그대로 남았는지 보는 순수 함수."""

from __future__ import annotations

import pytest

from argos.brain.event_detail_schema import missing_names, required_names
from argos.brain.event_summary_input import per_doc_budget


def test_transliterated_name_is_detected_as_missing():
    required = required_names(
        [["Claude Duet"]],
        "Anthropic shipped Claude Duet today",
        titles=["Anthropic launches Claude Duet"],
    )
    assert required == ["Claude Duet"]
    assert missing_names("앤트로픽이 클라우드 둈트를 공개했다", required) == ["Claude Duet"]
    assert missing_names("Anthropic이 Claude Duet을 공개했다", required) == []


def test_missing_check_ignores_case():
    assert missing_names("openai가 발표", ["OpenAI"]) == []


def test_only_latin_names_of_two_or_more_chars_in_the_evidence_and_a_title():
    evidence = "OpenAI and X released GPT-6. 오픈AI 발표"
    required = required_names(
        [["OpenAI", "X", "엔비디아", "GPT-6", "Gemini"]],
        evidence,
        titles=["OpenAI and X release GPT-6, Gemini rival"],
    )
    # X: 1자, 엔비디아: 라틴 문자 없음, Gemini: 근거 텍스트에 없음
    assert required == ["OpenAI", "GPT-6"]


def test_body_only_generic_entities_are_not_required():
    """실측 잡음(ARG-308): 본문에만 나온 일반어는 필수 이름이 아니다."""
    evidence = (
        "Claude Duet reads PDFs. A German-language campaign was disrupted. Claude Duet"
    )
    required = required_names(
        [["Claude Duet", "PDFs", "German-language"]],
        evidence,
        titles=["Anthropic launches Claude Duet"],
    )
    assert required == ["Claude Duet"]


def test_lowercase_suffix_form_is_dropped_even_in_a_title():
    required = required_names(
        [["German-language", "OpenAI"]],
        "OpenAI German-language",
        titles=["OpenAI disrupts German-language influence operation"],
    )
    assert required == ["OpenAI"]


def test_openai_influence_report_scenario_requires_only_title_names():
    """사건 bcac21ae: 기사 7건, 'German-language'가 두 번 다 빠져 실패하던 사건."""
    titles = [
        "OpenAI disrupts covert influence operations",
        "OpenAI report: state actors used ChatGPT for propaganda",
        "OpenAI bans accounts tied to influence campaigns",
        "Inside OpenAI's latest threat report",
        "ChatGPT misuse report from OpenAI",
        "OpenAI says Russian, Chinese groups used its models",
        "OpenAI threat intelligence update",
    ]
    bodies = " ".join(
        f"{title}. A German-language network posted PDFs and memes via ChatGPT." for title in titles
    )
    bodies += " Russia was named in the report."
    doc_names = [["OpenAI", "ChatGPT", "Russia", "German-language", "PDFs"] for _ in titles]
    required = required_names(doc_names, bodies, titles=titles)
    assert "German-language" not in required
    assert "PDFs" not in required
    # 재실측: Russia는 제목 1/7에만 나온다 — 나라 이름 번역('러시아')은 정당하다.
    assert "Russia" not in required
    # ChatGPT도 제목 2/7뿐이라 사건 중심 이름이 아니다. 과반(4/7 이상)은 OpenAI뿐.
    assert required == ["OpenAI"]
    output = "OpenAI가 러시아·중국 세력의 독일어 영향 공작을 차단했다."
    assert missing_names(output, required) == []


def test_two_article_launch_keeps_the_product_named_in_both_titles():
    """Claude Duet 시나리오: 두 제목 모두에 나오는 제품 이름은 필수로 남는다."""
    titles = ["Anthropic launches Claude Duet", "Hands-on with Claude Duet"]
    evidence = "\n".join(titles) + " Claude Duet pairs two models. Anthropic says it ships today."
    required = required_names(
        [["Anthropic", "Claude Duet"], ["Claude Duet"]], evidence, titles=titles
    )
    assert required == ["Claude Duet", "Anthropic"]  # 2/2, 1/2 — 둘 다 과반(ceil(2/2)=1)
    assert missing_names("클라우드 둈트 출시", required) == ["Claude Duet", "Anthropic"]


def test_single_article_event_requires_names_from_its_title():
    required = required_names(
        [["Scion", "Google", "Mononoke"]],
        "Scion by Google. Critics compare it to Mononoke.",
        titles=["Google unveils Scion"],
    )
    assert required == ["Scion", "Google"]


def test_majority_is_counted_over_articles_that_have_a_title():
    required = required_names(
        [["Scion"], ["Scion"], ["Scion"]],
        "Scion Scion",
        titles=["Scion launch", None, ""],
    )
    assert required == ["Scion"]


def test_ranks_by_document_count_and_caps_at_three():
    evidence = "Alpha Beta Gamma Delta Epsilon"
    doc_names = [
        ["Beta", "Gamma", "Delta"],
        ["Beta", "Gamma"],
        ["Beta", "Epsilon", "Alpha"],
    ]
    required = required_names(
        doc_names, evidence, titles=["Alpha Beta Gamma Delta Epsilon roundup"]
    )
    assert required == ["Beta", "Gamma", "Delta"]


def test_dedupes_case_insensitively_keeping_the_first_spelling():
    required = required_names([["OpenAI"], ["openai"]], "OpenAI openai", titles=["OpenAI news"])
    assert required == ["OpenAI"]


def test_no_names_or_no_titles_means_nothing_required():
    assert required_names([], "text") == []
    assert required_names([["OpenAI"]], "OpenAI") == []
    assert missing_names("anything", []) == []


def test_headline_fragments_are_not_required():
    """소급 실측(2026-10-29): 헤드라인 조각이 필수로 걸려 기사 1건 사건이 두 번 다 실패하던 것.

    ``LLM``은 예전엔 필수로 남겼으나 ARG-352부터 흔한 약어라 빠진다 — 한국어 요약은
    약어를 빼거나 풀어 쓰는 것이 정당하다.
    """
    title = "Letting Large Models Debate: The First Multilingual LLM Debate Competition"
    body = "We let large models debate each other. Each LLM argues in turn; the debate is judged."
    required = required_names(
        [["Letting Large Models Debate", "Debate Competition", "LLM"]],
        f"{title}\n{body}",
        titles=[title],
    )
    assert required == []


def test_marked_name_inside_a_fragment_is_kept_as_its_core():
    title = "Personalize ChatGPT with custom instructions"
    required = required_names(
        [["Personalize ChatGPT", "ChatGPT"]],
        f"{title}\nCustom instructions arrive for every plan.",
        titles=[title],
    )
    assert required == ["ChatGPT"]


def test_plain_name_needs_the_same_spelling_outside_the_title():
    title = "Rearchitecting Hugging Face Uploads and Downloads"
    body = "Hugging Face moved storage to Xet. Faster downloads for everyone."
    required = required_names(
        [["Rearchitecting Hugging Face Uploads", "Downloads", "Hugging Face"]],
        f"{title}\n{body}",
        titles=[title],
    )
    # 조각: 제목 밖에 없음 / Downloads: 소문자 꼴(downloads)이 본문에 있음 → 일반어
    assert required == ["Hugging Face"]


def test_title_that_is_itself_the_name_still_counts_body_mentions():
    """Codex P2(PR #155): 제목이 곧 이름이면 제목을 지울 때 본문 언급까지 지워지면 안 된다."""
    required = required_names(
        [["Hugging Face"]],
        "Hugging Face\nHugging Face released a new model.",
        titles=["Hugging Face"],
    )
    assert required == ["Hugging Face"]
    # 제목 사본뿐이면(본문 언급 없음) 여전히 조각과 같은 취급이다.
    assert required_names([["Hugging Face"]], "Hugging Face\nA new model.", titles=["Hugging Face"]) == []


def test_quantities_and_hyphen_words_are_not_proper_names():
    title = "Train 400x faster Static Embedding Models with Long-context Retrieval"
    body = "Static embedding models with long-context retrieval train 400x faster."
    required = required_names(
        [["Train 400x", "Long-context", "Long-context Retrieval"]],
        f"{title}\n{body}",
        titles=[title],
    )
    assert required == []


def test_dotted_and_numbered_names_are_kept_even_with_a_short_body():
    """본문이 짧아 이름이 제목에만 있어도, 철자로 드러나는 이름은 남는다."""
    required = required_names(
        [["Welcome Fireworks.ai", "GPT-4.1"]],
        "Welcome Fireworks.ai serving GPT-4.1",
        titles=["Welcome Fireworks.ai serving GPT-4.1"],
    )
    assert required == ["Fireworks.ai", "GPT-4.1"]


def test_fragment_filter_never_promotes_a_name_that_was_not_required():
    """조각이 빠진 자리를 상위 3개 밖 이름이 채우지 않는다 — 검증은 줄기만 한다."""
    title = "Build Datasets A Better Way Execute Actions with Gradio"
    body = "Gradio ships it. Gradio again."
    required = required_names(
        [["Build Datasets", "A Better Way", "Execute Actions", "Gradio"]],
        f"{title}\n{body}",
        titles=[title],
    )
    assert required == []


def _required_from_title(name: str, title: str) -> list[str]:
    evidence = f"{title}\n{name} is mentioned in the body too."
    return required_names([[name]], evidence, titles=[title])


@pytest.mark.parametrize(
    "token",
    [
        "HN", "RUN", "LLMs", "APIs", "GPU's", "AI", "OS", "MB", "FAST",
        "AI-Native", "LLM-as-a-Judge", "CI/CD", "US",
    ],
)
def test_common_acronyms_are_not_required(token):
    """ARG-352: 흔한 약어·일반어는 요약에서 빠져도 정당하다."""
    assert _required_from_title(token, f"Show {token} something") == []


@pytest.mark.parametrize(
    "name",
    ["OpenAI", "GPT-5", "SQLite", "IBM", "AWS", "ChatGPT", "AI-2027", "Traceforce.ai"],
)
def test_real_names_stay_required(name):
    assert _required_from_title(name, f"Show {name} something") == [name]


def test_show_hn_title_requires_only_the_product():
    title = "Show HN: Traceforce – SQLite for agents"
    required = required_names(
        [["Show HN", "HN", "SQLite"]],
        f"{title}\nShow HN post about SQLite.",
        titles=[title],
    )
    assert required == ["SQLite"]


def test_run_title_requires_nothing():
    assert _required_from_title("RUN", "RUN: a small tool") == []


def test_mixed_name_keeps_the_company():
    assert _required_from_title("OpenAI API", "OpenAI API update") == ["OpenAI"]


def test_acronym_only_run_is_not_replaced_by_a_later_name():
    """옛 핵심 ``AI``의 일부만 허용한다 — 뒤의 ``GPT-5``가 새로 필수가 되지 않는다."""
    assert _required_from_title("AI for GPT-5", "AI for GPT-5 users") == []


def test_transliterated_openai_still_fails():
    required = _required_from_title("OpenAI API", "OpenAI API update")
    assert missing_names("오픈AI가 API를 냈다", required) == ["OpenAI"]


@pytest.mark.parametrize("token", ["API-First", "Text-to-SQL"])
def test_joined_word_led_by_acronym_or_holding_a_connective_is_not_required(token):
    assert _required_from_title(token, f"Show {token} something") == []


@pytest.mark.parametrize("name", ["Meta-AI", "Open-AI", "Character-AI"])
def test_hyphenated_product_ending_in_an_acronym_stays_required(name):
    """뒤에 붙은 약어만으로는 일반어가 아니다 — 회사·제품 이름이 이 꼴이다."""
    assert _required_from_title(name, f"Show {name} something") == [name]


@pytest.mark.parametrize("token", ["U.S.", "U.K.", "U.S.A.", "U.S.'s"])
def test_dotted_abbreviations_are_not_required(token):
    assert _required_from_title(token, f"Show {token} something") == []


@pytest.mark.parametrize(
    "token",
    (
        "SSH TLS USB PC ID IP TTS RL LTE PII FLOP DOCX EN DE SF YC DATA TIME PATH CALL "
        "INDEX MIN NATIVE"
    ).split(),
)
def test_acronyms_from_the_backlog_are_not_required(token):
    assert _required_from_title(token, f"Show {token} something") == []


@pytest.mark.parametrize("batch", ["YC S26", "YC W25", "YC F26", "YC X25"])
def test_yc_batch_tags_require_nothing(batch):
    assert _required_from_title(batch, f"Launch HN: Traceforce ({batch})") == []


def test_batch_shaped_token_without_yc_is_unchanged():
    assert _required_from_title("Galaxy S26", "Galaxy S26 announced") == ["S26"]


@pytest.mark.parametrize(
    "name",
    [
        "IBM", "AWS", "NVIDIA", "AMD", "MCP", "LEGO", "CERN", "AT&T", "RISC-V", "GPT-OSS",
        "DBS", "KBS", "ENS", "CIS", "ARS", "MLS", "OSS", "D.B.S",
    ],
)
def test_all_caps_real_names_stay_required(name):
    assert _required_from_title(name, f"Show {name} something") == [name]


def test_company_before_a_common_acronym_is_kept():
    assert _required_from_title("AMD GPU", "AMD GPU roadmap") == ["AMD"]


def test_bank_name_ending_in_capital_s_is_not_read_as_a_plural():
    """``DBS``는 ``DB``의 복수형이 아니다 — 복수 표시는 소문자 ``s``뿐이다."""
    assert _required_from_title("DBS Bank", "DBS Bank update") == ["DBS"]


@pytest.mark.parametrize("token", ["GPUs", "FLOPs"])
def test_lowercase_plural_acronyms_are_not_required(token):
    assert _required_from_title(token, f"Show {token} something") == []


def test_per_doc_budget_splits_and_clamps():
    assert per_doc_budget(budget=60_000, n_docs=4, floor=1500, cap=6000) == 6000
    assert per_doc_budget(budget=60_000, n_docs=20, floor=1500, cap=6000) == 3000
    assert per_doc_budget(budget=60_000, n_docs=100, floor=1500, cap=6000) == 1500
    assert per_doc_budget(budget=60_000, n_docs=0, floor=1500, cap=6000) == 6000
    # cap below floor (tiny doc_max_chars setting) wins
    assert per_doc_budget(budget=60_000, n_docs=100, floor=1500, cap=800) == 800
