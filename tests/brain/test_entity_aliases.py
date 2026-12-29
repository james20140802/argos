"""같은 기술의 다른 이름 별칭 규칙 — ARG-312. 순수 함수만, DB 없이."""

from __future__ import annotations

import uuid

import pytest

from argos.brain import entity_aliases as ea


def test_spacing_key_drops_spaces_only():
    assert ea.spacing_key("hugging face") == "huggingface"
    assert ea.spacing_key("huggingface") == "huggingface"
    assert ea.spacing_key("claude opus 5") == "claudeopus5"


def test_version_signature_separates_versions():
    assert ea.version_signature("claude opus 5") != ea.version_signature("claude opus 5.5")
    assert ea.version_signature("scion") != ea.version_signature("scion 35b")
    assert ea.version_signature("scion") == ()
    assert ea.version_signature("scion 35b") == ("35",)
    assert ea.version_signature("flux2") == ea.version_signature("flux 2") == ("2",)
    # 숫자 덩어리 경계는 보존한다: "5 5"는 "55"가 아니다.
    assert ea.version_signature("opus 5 5") != ea.version_signature("opus 55")


def test_spacing_edges_merge_same_signature_only():
    keys = ["huggingface", "hugging face", "flux2", "flux 2", "backend", "back end", "solo"]
    edges = ea.spacing_edges(keys)
    pairs = {frozenset((e.a, e.b)) for e in edges}
    assert pairs == {
        frozenset(("huggingface", "hugging face")),
        frozenset(("flux2", "flux 2")),
        frozenset(("backend", "back end")),
    }
    assert all(e.rule == ea.AliasRule.SPACING for e in edges)


def test_spacing_edges_reject_version_mismatch():
    # 공백을 빼면 같은 키지만 숫자 덩어리가 달라 합치지 않는다.
    assert ea.spacing_edges(["opus 55", "opus 5 5"]) == []


def test_spacing_variants_collapse_to_deterministic_canonical():
    edges = ea.spacing_edges(["a b c", "ab c", "abc"])
    groups = ea.build_alias_groups(edges, {"a b c": 1, "ab c": 1, "abc": 5})
    assert len(groups) == 1
    assert groups[0].canonical == "abc"
    assert set(groups[0].aliases) == {"a b c", "ab c"}
    again = ea.build_alias_groups(list(reversed(edges)), {"a b c": 1, "ab c": 1, "abc": 5})
    assert again == groups


def test_groups_reject_edges_with_different_version_signature():
    edge = ea.AliasEdge("claude opus 5", "opus 5.5", ea.AliasRule.VENDOR_PREFIX)
    assert ea.build_alias_groups([edge], {}) == []


def test_groups_pick_canonical_by_docs_then_short_key_then_alpha():
    edges = [ea.AliasEdge("openai codex", "codex", ea.AliasRule.VENDOR_PREFIX)]
    assert ea.build_alias_groups(edges, {"openai codex": 9, "codex": 30})[0].canonical == "codex"
    # 동률이면 짧은 키
    assert ea.build_alias_groups(edges, {"openai codex": 9, "codex": 9})[0].canonical == "codex"
    # 문서 수가 더 많으면 긴 쪽이 대표다
    assert (
        ea.build_alias_groups(edges, {"openai codex": 30, "codex": 9})[0].canonical
        == "openai codex"
    )


def test_chain_of_vendor_and_spacing_edges_folds_into_one_group():
    edges = [
        ea.AliasEdge("openai codex", "codex", ea.AliasRule.VENDOR_PREFIX),
        ea.AliasEdge("open ai codex", "openai codex", ea.AliasRule.SPACING),
    ]
    groups = ea.build_alias_groups(edges, {"codex": 20, "openai codex": 9, "open ai codex": 1})
    assert len(groups) == 1
    assert groups[0].canonical == "codex"
    assert set(groups[0].aliases) == {"openai codex", "open ai codex"}
    assert groups[0].rules["openai codex"] is ea.AliasRule.VENDOR_PREFIX


# ----- 규칙 B: 회사 접두어 ------------------------------------------------- #

_KEYS = [
    # 뿌리 openai / claude / nvidia / google / microsoft / windows 11
    "openai", "openai codex", "openai api", "openai anthropic",
    "claude", "claude opus 5", "claude opus 5.5", "claude code", "claude agent",
    "claude max", "claude pro",
    "nvidia", "nvidia cuda", "nvidia gpu", "nvidia gemma",
    "google", "google gemini", "google chrome", "google gemma", "google search",
    "microsoft", "microsoft openai", "microsoft azure", "microsoft copilot",
    "windows 11", "windows 11 pro", "windows 11 home", "windows 11 enterprise",
    # 접두어 없는 쪽(합쳐질 수 있는 대표 후보)
    "codex", "api", "opus 5", "opus 5.5", "code", "agent", "max", "pro", "cuda", "gpu",
    "gemini", "chrome", "gemma", "anthropic", "pro 11",
    "anthropic api", "anthropic sdk", "anthropic console",
    # "뿌리 X"에서 X도 이름이어야 뿌리로 센다
    "azure", "copilot", "sdk", "console", "home", "enterprise", "search",
    # 제품도 따르는 이름을 거느리면 뿌리가 된다 (opus 5 -> opus 5 max ...)
    "opus 5 max", "opus 5 pro", "opus 5 mini", "mini",
]
_DOCS = {
    "openai codex": 9, "openai api": 7, "openai anthropic": 3,
    "claude opus 5": 18, "claude opus 5.5": 4, "claude code": 40, "claude agent": 6,
    "claude max": 5, "claude pro": 5,
    "nvidia cuda": 3, "nvidia gpu": 6, "nvidia gemma": 5,
    "google gemini": 2, "google chrome": 4, "google gemma": 5, "google search": 3,
    "microsoft openai": 8, "microsoft azure": 4, "microsoft copilot": 4,
    "windows 11 pro": 5,
    "codex": 12, "api": 90, "opus 5": 7, "opus 5.5": 3, "code": 80, "agent": 70,
    "max": 20, "pro": 20, "cuda": 6, "gpu": 40, "gemini": 30, "chrome": 15, "gemma": 8,
    "anthropic": 50, "openai": 100, "claude": 120, "nvidia": 60, "google": 90,
    "microsoft": 70, "windows 11": 10,
}
# 실측 소문자 비율
_RATIOS = {
    "codex": 0.07, "opus 5": 0.04, "opus 5.5": 0.04, "cuda": 0.0, "chrome": 0.13,
    "gemini": 0.05, "code": 0.75, "agent": 0.88, "max": 0.49, "gemma": 0.0,
    "gpu": 0.0, "api": 0.3, "anthropic": 0.0, "pro": 0.5,
}


def _decide(ratios=None, docs=None, keys=None):
    keys = frozenset(keys or _KEYS)
    docs = docs or _DOCS
    table = _RATIOS if ratios is None else ratios
    stats = ea.VendorStats(
        keys=keys,
        roots=ea.find_roots(keys),
        doc_counts=docs,
        lowercase_ratios=lambda bases: {b: table[b] for b in bases if b in table},
    )
    cands = ea.vendor_candidates(keys, stats.roots)
    decision = ea.decide_vendor_prefix(cands, stats)
    merged = {(e.a, e.b) for e in decision.edges}
    held = {(h.alias, h.base): h.reason for h in decision.held}
    return merged, held


def test_find_roots_comes_from_corpus_not_a_list():
    roots = ea.find_roots(_KEYS)
    assert {"openai", "claude", "nvidia", "google", "microsoft"} <= roots
    # 따르는 이름이 3개 미만이면 뿌리가 아니다 (codex는 따르는 이름이 없다)
    assert "codex" not in roots and "gemini" not in roots


def test_vendor_prefix_merges_distinctive_names_with_literal_evidence():
    merged, _ = _decide()
    assert ("openai codex", "codex") in merged
    assert ("claude opus 5", "opus 5") in merged
    assert ("claude opus 5.5", "opus 5.5") in merged
    assert ("nvidia cuda", "cuda") in merged
    assert ("google chrome", "chrome") in merged
    assert ("google gemini", "gemini") in merged  # 문서 2개, 경계


def test_vendor_prefix_holds_common_words_by_lowercase_ratio():
    merged, held = _decide()
    assert ("claude code", "code") not in merged
    assert held[("claude code", "code")] == ea.HOLD_BASE_LOWERCASE
    assert held[("claude agent", "agent")] == ea.HOLD_BASE_LOWERCASE


def test_vendor_prefix_holds_short_single_words():
    merged, held = _decide()
    for alias, base in [("claude max", "max"), ("claude pro", "pro"), ("openai api", "api")]:
        assert (alias, base) not in merged
        assert held[(alias, base)] == ea.HOLD_BASE_TOO_SHORT
    assert held[("nvidia gpu", "gpu")] == ea.HOLD_BASE_TOO_SHORT


def test_vendor_prefix_holds_short_multiword_acronyms_too():
    # "google i o" -> "i o" (I/O): 낱말이 둘이어도 글자 수는 2 — 합치지 않는다
    keys = [*_KEYS, "google i o", "i o"]
    docs = {**_DOCS, "google i o": 5, "i o": 10}
    merged, held = _decide(keys=keys, docs=docs, ratios={**_RATIOS, "i o": 0.0})
    assert ("google i o", "i o") not in merged
    assert held[("google i o", "i o")] == ea.HOLD_BASE_TOO_SHORT


def test_vendor_prefix_never_collapses_a_vendor_into_its_partner():
    merged, held = _decide()
    assert ("microsoft openai", "openai") not in merged
    assert held[("microsoft openai", "openai")] == ea.HOLD_BASE_IS_VENDOR


def test_vendor_prefix_allows_a_root_base_only_when_the_vendor_is_bigger():
    # opus 5도 "opus 5 max" 등을 거느려 뿌리지만, claude(120건)가 opus 5(7건)보다 크므로 접두어다.
    assert "opus 5" in ea.find_roots(_KEYS)
    merged, _ = _decide()
    assert ("claude opus 5", "opus 5") in merged
    # 반대로 B 쪽이 더 크면 막는다
    docs = {**_DOCS, "opus 5": 500}
    merged, held = _decide(docs=docs)
    assert ("claude opus 5", "opus 5") not in merged
    assert held[("claude opus 5", "opus 5")] == ea.HOLD_BASE_IS_VENDOR


def test_vendor_prefix_does_not_hold_a_base_just_for_being_frequent():
    # codex·chrome처럼 흔한 제품은 문서 비율이 높다. 일반 낱말 거름은 소문자 비율이 맡는다.
    docs = {**_DOCS, "chrome": 5000, "codex": 5000}
    merged, _ = _decide(docs=docs)
    assert ("google chrome", "chrome") in merged
    assert ("openai codex", "codex") in merged


def test_vendor_prefix_needs_two_literal_documents():
    docs = {**_DOCS, "google gemini": 1}
    merged, held = _decide(docs=docs)
    assert ("google gemini", "gemini") not in merged
    assert held[("google gemini", "gemini")] == ea.HOLD_FEW_LITERAL_DOCS


def test_vendor_prefix_ties_between_rival_vendors_are_held():
    # nvidia gemma 5 vs google gemma 5 — 동률이면 둘 다 보류(AC4)
    merged, held = _decide()
    assert ("nvidia gemma", "gemma") not in merged and ("google gemma", "gemma") not in merged
    assert held[("nvidia gemma", "gemma")] == ea.HOLD_COMPETING_VENDOR
    assert held[("google gemma", "gemma")] == ea.HOLD_COMPETING_VENDOR


def test_vendor_prefix_clear_winner_over_rival_is_merged():
    docs = {**_DOCS, "nvidia gemma": 1, "google gemma": 9}
    keys = _KEYS
    merged, held = _decide(docs=docs, keys=keys)
    # 9 >= 3 * 1 이면 google 쪽만 합친다. nvidia gemma는 문서 1개라 어차피 보류.
    assert ("google gemma", "gemma") in merged
    assert ("nvidia gemma", "gemma") not in merged
    # 3배 미만이면 보류
    docs = {**_DOCS, "nvidia gemma": 4, "google gemma": 9}
    merged, held = _decide(docs=docs)
    assert ("google gemma", "gemma") not in merged
    assert held[("google gemma", "gemma")] == ea.HOLD_COMPETING_VENDOR


def test_vendor_prefix_unverifiable_base_is_held():
    merged, held = _decide(ratios={})  # 비율을 하나도 못 구함
    assert merged == set()
    assert held[("openai codex", "codex")] == ea.HOLD_BASE_UNVERIFIED


def test_vendor_prefix_never_merges_across_versions():
    # "windows 11" 뿌리의 "windows 11 pro" -> "pro": 서명 ("11",) != ()
    merged, held = _decide()
    assert ("windows 11 pro", "pro") not in merged
    assert held[("windows 11 pro", "pro")] == ea.HOLD_VERSION_MISMATCH
    # claude opus 5.5 는 opus 5 로 가지 않는다 (base가 opus 5.5라서 서명이 같은 쪽만)
    assert ("claude opus 5.5", "opus 5") not in merged


def test_vendor_prefix_missing_base_is_held_not_created():
    keys = [k for k in _KEYS if k != "codex"] + ["openai sora", "sora"]
    merged, held = _decide(keys=keys)
    assert ("openai codex", "codex") not in merged
    assert held[("openai codex", "codex")] == ea.HOLD_BASE_MISSING


def test_vendor_decision_is_deterministic():
    first = _decide()
    assert _decide() == first


def test_lowercase_ratios_counts_case_sensitive_surface_forms():
    texts = [
        "Use the Codex agent. codex is great. CODEX too.",
        "Write code, then more code. Code review.",
        "Claude Opus 5 shipped; opus 5 was fast.",
    ]
    ratios = ea.lowercase_ratios(texts, ["codex", "code", "opus 5", "missing"])
    assert ratios["codex"] == 1 / 3
    assert ratios["code"] == 2 / 3
    assert ratios["opus 5"] == 1 / 2
    assert "missing" not in ratios  # 한 번도 안 나오면 비율을 만들지 않는다


# ----- 계획 계산 ------------------------------------------------------------ #


def _inputs(existing=(), texts=None, keys=None, docs=None):
    keys = list(keys or _KEYS + ["hugging face", "huggingface"])
    ids = {key: uuid.uuid5(uuid.NAMESPACE_DNS, key) for key in keys}
    entities = tuple(ea.EntityRow(ids[key], key, key.title()) for key in keys)
    texts = texts or [
        # 소문자 비율은 이 본문에서 계산된다.
        "Codex and Opus 5 and Opus 5.5 and CUDA and Chrome and Gemini. Codex, Gemini.",
        # 뿌리(접두어) 쪽도 고유명으로 쓰였음이 본문에서 확인돼야 믿는다
        "OpenAI, Claude, NVIDIA, Google, Microsoft, Anthropic and Windows 11 all shipped.",
        "Write code. Run the agent. code code code agent agent.",
    ]
    return ea.AliasInputs(
        entities=entities,
        doc_counts=docs or {**_DOCS, "hugging face": 4, "huggingface": 9},
        texts=texts,
        existing=tuple(existing),
    ), ids


def test_trusted_vendors_drop_generic_words_and_barely_seen_roots():
    roots = frozenset({"openai", "open", "adam", "claude"})
    docs = {"openai": 40, "open": 30, "adam": 1, "claude": 20}
    ratios = {"openai": 0.05, "open": 0.9, "adam": 0.0, "claude": 0.08}
    trusted = ea.trusted_vendors(roots, docs, lambda names: {n: ratios[n] for n in names})
    # open: 일반 낱말(소문자 비율 높음), adam: 이름으로 한 문서에만 나옴
    assert trusted == frozenset({"openai", "claude"})
    # 비율을 못 구한 뿌리는 믿지 않는다
    assert ea.trusted_vendors(roots, docs, lambda names: {}) == frozenset()


def test_plan_does_not_merge_when_vendor_is_a_generic_word():
    inputs, _ = _inputs(
        texts=[
            "Codex and CUDA. codex, cuda.",
            "we claude it and openai it: claude claude claude openai openai openai",
        ]
    )
    plan = ea.compute_alias_plan(inputs)
    assert not any(link.alias_key.startswith(("claude ", "openai ")) for link in plan.added)


def test_plan_adds_expected_links_and_reports_held_reasons():
    inputs, ids = _inputs()
    plan = ea.compute_alias_plan(inputs)
    added = {(link.alias_key, link.canonical_key): link.rule for link in plan.added}
    assert added[("hugging face", "huggingface")] is ea.AliasRule.SPACING
    assert added[("openai codex", "codex")] is ea.AliasRule.VENDOR_PREFIX
    # 문서 수가 더 많은 쪽(claude opus 5, 18건)이 대표다
    assert added[("opus 5", "claude opus 5")] is ea.AliasRule.VENDOR_PREFIX
    assert ("claude code", "code") not in added
    assert ("claude opus 5.5", "opus 5") not in added
    assert plan.removed == () and plan.unchanged == 0
    assert plan.held_by_reason()[ea.HOLD_BASE_LOWERCASE] >= 2
    link = next(link for link in plan.added if link.alias_key == "openai codex")
    assert link.alias_id == ids["openai codex"] and link.canonical_id == ids["codex"]
    assert link.evidence["edges"][0]["literal_docs"] == 9


def test_plan_is_idempotent_after_applying_its_own_output():
    inputs, _ = _inputs()
    first = ea.compute_alias_plan(inputs)
    applied = [ea.ExistingAlias(link.alias_id, link.canonical_id, link.rule) for link in first.added]
    again = ea.compute_alias_plan(_inputs(existing=applied)[0])
    assert again.added == () and again.removed == ()
    assert again.unchanged == len(first.added)
    assert not again.changed


def test_plan_replaces_a_stale_auto_link_but_never_touches_manual_rows():
    _, ids = _inputs()
    stale = ea.ExistingAlias(ids["claude code"], ids["code"], ea.AliasRule.VENDOR_PREFIX)
    manual = ea.ExistingAlias(ids["pro 11"], ids["pro"], ea.AliasRule.MANUAL)
    plan = ea.compute_alias_plan(_inputs(existing=[stale, manual])[0])
    assert [link.alias_key for link in plan.removed] == ["claude code"]
    # 수동 행의 두 이름은 자동 판정에서 빠진다 -> 어떤 링크에도 나오지 않는다
    touched = set()
    for link in (*plan.added, *plan.removed):
        touched.update((link.alias_key, link.canonical_key))
    assert "pro 11" not in touched and "pro" not in touched


def test_plan_recanonicalizes_when_the_best_name_changes():
    _, ids = _inputs()
    old = ea.ExistingAlias(ids["codex"], ids["openai codex"], ea.AliasRule.VENDOR_PREFIX)
    plan = ea.compute_alias_plan(_inputs(existing=[old])[0])
    # 예전 방향(codex -> openai codex)은 지우고 새 방향으로 넣는다
    assert [link.alias_key for link in plan.removed] == ["codex"]
    assert any(link.alias_key == "openai codex" for link in plan.added)


def test_plan_is_deterministic():
    inputs, _ = _inputs()
    assert ea.compute_alias_plan(inputs) == ea.compute_alias_plan(inputs)


def test_thresholds_come_from_config():
    from argos.config import AliasConfig, UserConfig

    keys = ["openai", "openai codex", "codex", "openai sora", "sora", "openai gpt 6", "gpt 6"]
    assert "openai" in ea.find_roots(keys)
    assert "openai" not in ea.find_roots(keys, AliasConfig(min_root_followers=4))
    assert UserConfig.model_validate({"aliases": {"min_literal_docs": 5}}).aliases.min_literal_docs == 5


# ----- 운영 미리보기 오탐 3건 (2026-10-25) ------------------------------------ #
# 운영 DB 실측 문서 수·소문자 비율을 그대로 옮긴 작은 코퍼스. 합쳐지면 안 되는 3건과
# 같은 모양인데 합쳐져야 하는 정상 사례를 나란히 둔다.

_PROD_KEYS = [
    "openai", "anthropic", "codex", "claude", "claude code", "gemini", "kimi", "deepseek",
    "openai anthropic", "anthropic openai", "openai codex",
    "codex claude code",
    "gemini omni", "omni",
    "claude opus", "opus", "claude opus 5", "opus 5", "claude duet", "duet",
    "kimi k2", "k2", "deepseek r1", "r1",
    "hugging face", "huggingface",
]
_PROD_DOCS = {
    "openai": 447, "anthropic": 56, "codex": 161, "claude": 96, "claude code": 72,
    "gemini": 19, "kimi": 9, "deepseek": 18,
    "openai anthropic": 2, "anthropic openai": 2, "openai codex": 8,
    "codex claude code": 2,
    "gemini omni": 3, "omni": 2,
    "claude opus": 4, "opus": 8, "claude opus 5": 10, "opus 5": 12, "claude duet": 2, "duet": 1,
    "kimi k2": 3, "k2": 2, "deepseek r1": 3, "r1": 4,
    "hugging face": 46, "huggingface": 6,
}
_PROD_RATIOS = {
    "anthropic": 0.105, "codex": 0.031, "claude code": 0.031, "openai": 0.038, "omni": 0.117,
    "opus": 0.018, "opus 5": 0.024, "duet": 0.0, "k2": 0.091, "r1": 0.136,
}
_PROD_VENDORS = frozenset({"openai", "anthropic", "codex", "claude", "claude code", "gemini",
                           "kimi", "deepseek", "opus 5"})


def _decide_prod(cfg=None):
    keys = frozenset(_PROD_KEYS)
    stats = ea.VendorStats(
        keys=keys,
        roots=_PROD_VENDORS,
        doc_counts=_PROD_DOCS,
        lowercase_ratios=lambda bases: {b: _PROD_RATIOS[b] for b in bases if b in _PROD_RATIOS},
        vendors=_PROD_VENDORS,
    )
    decision = ea.decide_vendor_prefix(
        ea.vendor_candidates(keys, _PROD_VENDORS), stats, *([cfg] if cfg else [])
    )
    merged = {(e.a, e.b) for e in decision.edges}
    held = {(h.alias, h.base): h.reason for h in decision.held}
    return merged, held


def test_names_written_side_by_side_in_both_orders_are_not_merged():
    # openai anthropic -> anthropic: 접두어를 뗀 나머지가 다른 회사다
    merged, held = _decide_prod()
    assert ("openai anthropic", "anthropic") not in merged
    assert held[("openai anthropic", "anthropic")] == ea.HOLD_REVERSED_PAIR
    assert held[("anthropic openai", "openai")] == ea.HOLD_REVERSED_PAIR
    # 같은 회사-제품 모양이어도 거꾸로 쓴 이름이 없으면 그대로 합친다
    assert ("openai codex", "codex") in merged


def test_base_that_belongs_to_another_vendor_is_not_merged():
    # codex claude code -> claude code: claude code는 claude 쪽 제품이지 codex의 다른 이름이 아니다
    merged, held = _decide_prod()
    assert ("codex claude code", "claude code") not in merged
    assert held[("codex claude code", "claude code")] == ea.HOLD_BASE_HAS_OTHER_VENDOR
    # 나머지가 V 자신이 거느린 이름이면(opus 5는 접두어지만 claude 쪽) 통과한다
    assert ("claude opus 5", "opus 5") in merged


def test_short_plain_word_needs_stronger_proper_noun_evidence():
    # omni -> gemini omni: 짧은 일반어(소문자 0.12)가 한 회사 제품으로 끌려가면 안 된다
    merged, held = _decide_prod()
    assert ("gemini omni", "omni") not in merged
    assert held[("gemini omni", "omni")] == ea.HOLD_SHORT_BASE_LOWERCASE
    # 같은 길이라도 거의 늘 대문자로 쓰이는 제품명은 합친다
    assert ("claude opus", "opus") in merged
    assert ("claude duet", "duet") in merged
    # 숫자를 품은 짧은 이름은 이 검사 대상이 아니다
    assert ("kimi k2", "k2") in merged
    assert ("deepseek r1", "r1") in merged


def test_short_word_thresholds_come_from_config():
    from argos.config import AliasConfig

    merged, _ = _decide_prod(AliasConfig(max_short_word_lowercase_ratio=0.2))
    assert ("gemini omni", "omni") in merged
    merged, held = _decide_prod(AliasConfig(short_word_length=4))
    assert ("gemini omni", "omni") in merged  # 4글자는 더 이상 "짧은 낱말"이 아니다


def test_plan_keeps_merging_spacing_variants_alongside_the_new_holds():
    keys = _PROD_KEYS
    ids = {key: uuid.uuid5(uuid.NAMESPACE_DNS, key) for key in keys}
    inputs = ea.AliasInputs(
        entities=tuple(ea.EntityRow(ids[k], k, k.title()) for k in keys),
        doc_counts=_PROD_DOCS,
        texts=["OpenAI, Anthropic, Codex, Claude, Claude Code, Gemini, Kimi, DeepSeek, Opus 5."] * 3,
        existing=(),
    )
    plan = ea.compute_alias_plan(inputs)
    added = {(link.alias_key, link.canonical_key) for link in plan.added}
    assert ("huggingface", "hugging face") in added
    assert not any(alias in {"openai anthropic", "codex claude code", "omni"} for alias, _ in added)


# --- ARG-349: 사람이 끊은 쌍 ---------------------------------------------------


def _blocked_plan(keys, blocked, existing=(), docs=None):
    from dataclasses import replace

    ids = {k: uuid.uuid5(uuid.NAMESPACE_DNS, k) for k in keys}
    inputs = ea.AliasInputs(
        entities=tuple(ea.EntityRow(ids[k], k, k) for k in keys),
        doc_counts=docs or {},
        texts=(),
        existing=tuple(ea.ExistingAlias(ids[a], ids[c], ea.AliasRule.SPACING) for a, c in existing),
    )
    if blocked:
        inputs = replace(
            inputs, blocked=frozenset(frozenset((ids[a], ids[b])) for a, b in blocked)
        )
    return ea.compute_alias_plan(inputs), ids


def _resulting(plan, existing):
    pairs = set(existing)
    pairs -= {(link.alias_key, link.canonical_key) for link in plan.removed}
    pairs |= {(link.alias_key, link.canonical_key) for link in plan.added}
    return pairs


def test_alias_plan_never_groups_blocked_pair_even_through_third_name():
    # 셋 다 공백 변형. 간선은 모두 첫 키("a bc")를 지나 뭉친다.
    keys = ["a bc", "ab c", "abc"]
    plan, _ = _blocked_plan(keys, [("abc", "ab c")], docs={"abc": 9})
    members = {link.alias_key for link in plan.added} | {link.canonical_key for link in plan.added}
    assert not {"abc", "ab c"} <= members


def test_alias_plan_keeps_third_name_with_current_canonical():
    # "a bc"를 거치는 간선뿐이라 순서가 없으면 뗀 이름("ab c")이 먼저 붙는다.
    keys = ["a bc", "ab c", "abc"]
    existing = [("a bc", "abc")]
    plan, _ = _blocked_plan(
        keys, [("ab c", "abc")], existing=existing, docs={"abc": 9, "a bc": 1, "ab c": 5}
    )
    assert _resulting(plan, existing) == {("a bc", "abc")}


def test_alias_plan_unchanged_without_blocks():
    inputs, _ = _inputs()
    from dataclasses import replace

    assert ea.compute_alias_plan(replace(inputs, blocked=frozenset())) == ea.compute_alias_plan(inputs)
    keys = ["a bc", "ab c", "abc"]
    plan, _ = _blocked_plan(keys, [], docs={"abc": 9})
    assert _resulting(plan, []) == {("a bc", "abc"), ("ab c", "abc")}


@pytest.mark.parametrize(
    "detached,third,canonical",
    [
        ("a bc", "ab c", "abc"),
        ("open ai sdk", "openai sdk", "openaisdk"),
    ],
)
def test_alias_plan_keeps_third_name_when_detached_name_is_the_spacing_anchor(
    detached, third, canonical
):
    # 떼어낸 이름이 사전순 첫 키 — 별 모양 간선의 중심이다.
    keys = [detached, third, canonical]
    assert min(keys) == detached
    existing = [(third, canonical)]
    docs = {canonical: 9, third: 1, detached: 5}
    plan, _ = _blocked_plan(keys, [(detached, canonical)], existing=existing, docs=docs)
    assert _resulting(plan, existing) == {(third, canonical)}
    # 반영한 결과에 다시 돌려도 바뀌지 않는다.
    again, _ = _blocked_plan(keys, [(detached, canonical)], existing=existing, docs=docs)
    assert not again.changed


def test_spacing_edges_add_all_pairs_only_for_blocked_buckets():
    keys = ["a bc", "ab c", "abc", "x yz", "xy z", "xyz"]
    plain = ea.spacing_edges(keys)
    edges = ea.spacing_edges(keys, frozenset({"abc"}))
    assert [(e.a, e.b) for e in edges if e.b.startswith("x")] == [
        (e.a, e.b) for e in plain if e.b.startswith("x")
    ]
    assert {(e.a, e.b) for e in edges} - {(e.a, e.b) for e in plain} == {("abc", "ab c")}


# --- ARG-317: 사람이 배정을 고친 이름이 대표로 남는다 -------------------------


@pytest.mark.parametrize(
    "held,canonical",
    [
        ((), "abc"),  # 문서가 가장 많은 이름
        (("ab c",), "ab c"),
        (("ab c", "a bc"), "abc"),  # 둘 이상이면 원래 규칙
    ],
)
def test_alias_canonical_prefers_the_only_manually_assigned_member(held, canonical):
    from dataclasses import replace

    keys = ["a bc", "ab c", "abc"]
    ids = {k: uuid.uuid5(uuid.NAMESPACE_DNS, k) for k in keys}
    inputs = ea.AliasInputs(
        entities=tuple(ea.EntityRow(ids[k], k, k) for k in keys),
        doc_counts={"abc": 9},
        texts=(),
        existing=(),
    )
    inputs = replace(inputs, manual_assigned=frozenset(ids[k] for k in held))
    plan = ea.compute_alias_plan(inputs)
    assert {link.canonical_key for link in plan.added} == {canonical}
    assert {link.alias_key for link in plan.added} == set(keys) - {canonical}


def test_alias_canonical_ignores_a_manual_row_on_a_name_that_is_now_an_alias():
    from dataclasses import replace

    keys = ["hug face", "hugface"]
    ids = {k: uuid.uuid5(uuid.NAMESPACE_DNS, k) for k in keys}
    inputs = ea.AliasInputs(
        entities=tuple(ea.EntityRow(ids[k], k, k) for k in keys),
        doc_counts={"hugface": 50},
        texts=(),
        existing=(ea.ExistingAlias(ids["hug face"], ids["hugface"], ea.AliasRule.SPACING),),
    )
    plan = ea.compute_alias_plan(replace(inputs, manual_assigned=frozenset({ids["hug face"]})))
    assert not plan.changed


def _pinned_plan(existing, doc_counts, keys=("hug face", "hugface")):
    """``hug face``가 "기술 아님"으로 고정된 상태의 계획 (ARG-348)."""
    ids = {k: uuid.uuid5(uuid.NAMESPACE_DNS, k) for k in keys}
    return ea.compute_alias_plan(
        ea.AliasInputs(
            entities=tuple(ea.EntityRow(ids[k], k, k) for k in keys),
            doc_counts=doc_counts,
            texts=(),
            existing=tuple(
                ea.ExistingAlias(ids[a], ids[c], ea.AliasRule.SPACING) for a, c in existing
            ),
            pinned=frozenset({ids["hug face"]}),
        )
    )


def test_pinned_canonical_stays_when_only_its_own_alias_grows():
    plan = _pinned_plan([("hugface", "hug face")], {"hugface": 50, "hug face": 1})
    assert not plan.changed


def test_pinned_name_does_not_take_over_a_name_that_was_not_its_alias():
    # 따로 있던 이름은 진짜 기술일 수 있다 — 고정한 이름이 대표가 되어 가리면 안 된다.
    plan = _pinned_plan([], {"hugface": 50, "hug face": 1})
    assert {link.canonical_key for link in plan.added} == {"hugface"}
    keys = ("hug face", "hugface", "hugf ace")
    plan = _pinned_plan([("hugface", "hug face")], {"hugf ace": 50}, keys)
    assert {link.canonical_key for link in plan.added} == {"hugf ace"}
