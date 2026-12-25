"""Synthetic isolated PDF, no model or network needed."""
import shutil
from unittest.mock import Mock

import pytest

from certalpha import _paths, ingestion_notes as notes
from certalpha.literature_library import deletion_preview, delete_item
from certalpha.research_chat import _Tools
from scripts import workspace_server as ws
from test_literature_library import source

SHORT = r"""# 波动率互换的估值

## 核心问题
第 1 页给出估值定义，说明历史实现方差与未来累计方差的区别。估值需要对两部分相加后再开平方。
## 研究框架
变量 $x$ 表示累计方差。以下为公式的测试示例，实际数值需要对照原文核验。
$$V=\sqrt{x}$$"""


def sample(length=2220):
    # Synthetic prose for exact length and publication tests, never sent to a model.
    text = "# 中文测试\n"
    for title in ("数据", "模型", "公式", "检验过程", "结果"):
        text += f"\n## {title}\n第 1 页给出{title}的依据和解释。\n"
    text += "\n$$V=\\sqrt{x}$$\n"
    size = sum("\u4e00" <= c <= "\u9fff" for line in text.splitlines()
               if not line.startswith("#") for c in line)
    return text + "".join(chr(0x4e00 + i) for i in range(length-size))


NOTE = sample()


def test_minimum_body_excludes_headings_quotes_math_and_duplicate_paragraphs():
    notes.check_note(sample(2000), {1})
    assert notes.body_hanzi(sample(2000)) == 2000
    short = sample(1999)
    for pad in ("", "\n## 新标题", "\n> 中文整理", "\n" + r"$\text{省略}$",
                "\n\n" + short.splitlines()[-1], "\nABC 123！"):
        with pytest.raises(ValueError, match="2000"):
            notes.check_note(short + pad, {1})
    with pytest.raises(ValueError):
        notes.check_note(SHORT, {1})


@pytest.mark.parametrize("topic", ["数据", "模型", "公式", "检验过程", "结果"])
def test_require_each_topic_with_content(topic):
    with pytest.raises(ValueError, match=topic):
        notes.check_note(NOTE.replace("## " + topic, "## 其他"), {1})
    with pytest.raises(ValueError, match=topic):
        notes.check_note(NOTE.replace("## " + topic, "## " + topic + "\n## 其他"), {1})


def test_must_render_formula_or_explain_absence():
    no_math = NOTE.replace(r"$$V=\sqrt{x}$$", "")
    with pytest.raises(ValueError, match="公式"):
        notes.check_note(no_math, {1})
    notes.check_note(no_math.replace("## 公式", "## 公式\n原文未列公式。第 1 页仅给出定性的分类规则。"), {1})


@pytest.mark.parametrize("bad", ["\nV = sqrt(x)", "\n$x", "\n\\sqrt{x}", "\n第 9 页", "\n$$x^{2$$",
                                 "\n" + "English prose. " * 300])
def test_reject_invalid_note(bad):
    with pytest.raises(ValueError):
        notes.check_note(NOTE + bad, {1, 2})


def test_chat_to_note_and_deletion(tmp_path, monkeypatch):
    fixture = source(tmp_path)
    root = tmp_path / "shared"
    monkeypatch.setattr(_paths, "NOTES_DIR", root)
    monkeypatch.setattr(ws, "WORKDIR", tmp_path / "work")
    monkeypatch.setattr(ws, "_load_rag_summaries", lambda: {})
    monkeypatch.setattr(ws, "_load_groups", lambda: {})
    client = Mock()
    client.chat.return_value = NOTE
    monkeypatch.setattr(ws, "task_client", Mock(return_value=client))
    tool = _Tools(bridge=object(), notes_dir=str(root))
    tool.workflow_isolated = True
    tool.notes_dir = tmp_path / "session2"
    tool.sources = [dict(fixture, id="openalex:mock", pdf_url="https://example.org/sample.pdf")]
    tool._download_pdf_temp = lambda _: str(shutil.copyfile(
        tmp_path / "session/same-title.pdf", tmp_path / "download.pdf"))
    tool.enqueue_ingestion_note = lambda name: ws._start_ingestion_note(name, {"api_key": "fixture"})
    assert "verified_local" in tool.download_paper_pdf(1)
    notes._POOL.submit(lambda: None).result(timeout=15)
    doc = tool.sources[0]["rag_doc"]
    detail = ws._rag_article_detail(doc)
    assert detail["ingestionNote"]["text"].strip() == NOTE
    assert "PDF 原文第" in detail["text"] and NOTE not in detail["text"]
    assert not ws._start_ingestion_note(doc, {})["running"]
    client.chat.assert_called_once()
    prompt, payload = client.chat.call_args.args
    assert "LaTeX" in prompt and "中文" in prompt and "Momentum signal" in payload
    assert "2000" in prompt and "检验过程" in prompt
    assert "AI INVENTED" not in payload
    plan = deletion_preview(root, doc, "pdf")
    delete_item(root, doc, "pdf", plan["token"])
    assert ws._rag_article_detail(doc)["ingestionNote"] is None


def test_permission_and_retry(tmp_path, monkeypatch):
    meta = dict(pdfSha256="d"*64, pdfHashMatches=True, pageStoreValid=True,
                pageStore="test.pages.json", title="Test")
    store = dict(pdf_sha256=meta["pdfSha256"], pages=[dict(page_number=1, text="paper")])
    factory = Mock()
    def run(settings):
        result = notes.start("papermine_test.md", tmp_path, settings,
                             lambda _: (meta, store, None), factory)
        notes._POOL.submit(lambda: None).result(timeout=15)
        return result
    assert "error" in run({})
    monkeypatch.setattr(notes.Usage, "allows", lambda *args: False)
    run({"api_key": "fixture"})
    factory.assert_not_called()
    assert "权限" in notes.detail(tmp_path, meta)["error"]
    monkeypatch.setattr(notes.Usage, "allows", lambda *args: True)
    factory.return_value.chat.side_effect = [SHORT, NOTE]
    run({"api_key": "fixture"})
    assert "2000" in notes.detail(tmp_path, meta)["error"]
    assert not notes._path(tmp_path, meta).exists()
    assert factory.return_value.chat.call_count == 1
    run({"api_key": "fixture"})
    assert notes.detail(tmp_path, meta)["text"].strip() == NOTE
