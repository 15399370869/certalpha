"""Retrieval policy tests: unified gate must not depend on raw score scale."""
from certalpha.rag_policy import (DEFAULT_POLICY, NONE, STRONG, WEAK,
                                  has_shared_span, query_script)


def test_script_detection():
    assert query_script("低波动异象") == "cjk"
    assert query_script("factor momentum") == "latin"
    assert query_script("SLP拐点反转") == "cjk"


def test_shared_span_is_verbatim_only():
    text = "动量因子在A股截面存在反转，反转效应在下跌末端更强。"
    assert has_shared_span("反转效应", text, 4)
    assert not has_shared_span("反转收益", text, 4)


def test_real_chinese_query_is_strong():
    text = "低波动异象在2024年后失效，因子失效与样本区间有关。"
    assert DEFAULT_POLICY.classify("低波动异象 因子失效", text, 4.7) == STRONG


def test_short_chinese_query_needs_or_has_enough_score():
    # 2.3 is above the shared floor but below the strong score: a weak lead.
    assert DEFAULT_POLICY.classify("拐点反转", "反转因子的讨论。", 2.3) == WEAK
    # A verbatim four-character span promotes it without lowering the floor.
    assert DEFAULT_POLICY.classify("拐点反转", "本文讨论拐点反转因子。", 2.3) == STRONG


def test_nonsense_and_low_overlap_are_not_accepted():
    assert DEFAULT_POLICY.classify("zzz完全不存在的术语qqq", "强化学习在投资中的应用。", 1.8) == WEAK
    assert DEFAULT_POLICY.classify("完全虚构术语甲乙丙", "全省略。", 1.45) == WEAK
    assert DEFAULT_POLICY.classify("asdfghjkl qwertyuiop", "动量研究。", 0.58) == WEAK
    assert DEFAULT_POLICY.accepts("asdfghjkl qwertyuiop", "动量研究。", 0.58) is False
    assert DEFAULT_POLICY.classify("动量", "动量研究。", 0.05) == NONE


def test_english_query_uses_latin_scale():
    text = "We study factor momentum and machine learning in asset pricing."
    assert DEFAULT_POLICY.classify("factor momentum machine learning", text, 0.94) == STRONG
    assert DEFAULT_POLICY.classify("deep learning asset pricing", text, 0.61) == STRONG


def test_weak_can_be_opted_in_for_exploration():
    from dataclasses import replace
    relaxed = replace(DEFAULT_POLICY, include_weak=True)
    assert relaxed.accepts("拐点反转", "反转因子的讨论。", 2.3) is True
    assert DEFAULT_POLICY.accepts("拐点反转", "反转因子的讨论。", 2.3) is False


def test_policy_is_serialisable():
    payload = DEFAULT_POLICY.to_dict()
    assert payload["schema"] == "rag-policy/v1"
    assert payload["floor"] == 0.18
