from types import SimpleNamespace

import pytest

from certalpha.rag_numeric_review import review_empirical
from certalpha.rag_topic_lookup import parse_topic_request, topic_hits


def test_topic_parser_consumes_all_qualifiers():
    request = parse_topic_request("关于神经网络与资产定价的论文有哪些？")
    assert request.terms == ("neural network", "asset pricing") and not request.unit
    for extra in ("A股", "不含", "扣费后", "全球"):
        assert parse_topic_request("关于" + extra + "神经网络与资产定价的论文有哪些？") is None


@pytest.mark.parametrize(("body","mode"), [
    ("Intro. Our sample contains 35 firms. An observation.", "sample_quote"),
    ("Our sample contains 35 firms. Our sample contains 47 firms.", "sample_title_only"),
    ("Another study used a sample of 35 firms.", "sample_title_only"),
    ("Using a sample of 35 firms, earlier authors found an effect.", "sample_title_only"),
    ("Our sample contains 35 firms in 2000 and 47 in 2010.", "sample_title_only"),
    ("Our sample contains 35 firms. Our sample contains 47 firms " + "under observation "*20 + ".", "sample_title_only"),
    ("Our sample contains 35 factors.", "sample_title_only"),
    ("Our sample contains 35 firms", "sample_title_only"),
])
def test_count_requires_own_complete_unambiguous_sentence(body, mode):
    req = parse_topic_request("神经网络和资产定价研究的样本有多少家公司？")
    def chunk(text,start,heading):
        return SimpleNamespace(doc="d", text=text, char_start=start, document_sha256="v", heading=heading)
    head = chunk("# 原始文献: Neural Network and Asset Pricing", 0, "T")
    page = chunk(body, 81, "T / PDF 原文第 2 页")
    receipt = {"d":{"document_sha256":"v"}}
    [(chosen,actual,quote,start)] = topic_hits(req,[head,page],receipt,240)
    assert actual == mode
    if mode == "sample_quote":
        assert quote == "Our sample contains 35 firms."
        assert start-81 == body.index(quote)
    page.document_sha256 = "old"
    assert topic_hits(req,[head,page],receipt,240)[0][1] == "sample_title_only"
    assert topic_hits(req,[head,page],{"d":{"document_sha256":"new"}},240) == []


@pytest.mark.parametrize(("source","bad"),[
    ("Net return was −1.25%.", "Net return was 1.25%."),
    ("Net return was 0.1 bp.", "Net return was 0.1%."),
    ("RankIC was 0.012.", "RankIC was 0.021."),
    ("The sample had 120 firms.", "The sample had 120 stocks."),
    ("p < 0.05.", "p > 0.05."),
    ("p ≤ 0.05.", "p < 0.05."),
])
def test_withhold_changed_quantity_even_if_another_entry_supports_it(source,bad):
    entries = [dict(evidence_id="KB1",excerpt=source),dict(evidence_id="KB2",excerpt=bad)]
    reply,checks = review_empirical("[KB1] "+bad+"\n保留这一句。",entries)
    assert bad not in reply and "保留这一句" in reply
    assert checks == [dict(sentence=1,cited=["KB1"],reason="quantity_not_in_citation",withheld=True)]


def test_title_insufficient_and_paraphrase_remains_unverified():
    src = "Net return was −1.25 percent."
    good = dict(evidence_id="KB1",excerpt=src)
    assert review_empirical("[KB1] "+src,[good])[1] == []
    text,checks = review_empirical("[KB1] The return was -1.25%.",[good])
    assert "-1.25%" in text and checks[0]["reason"] == "scope_unverified"
    text,checks = review_empirical("[KB1] "+src,[dict(good,retrieval_confidence="topic_title")])
    assert "1.25" not in text and checks[0]["withheld"]
