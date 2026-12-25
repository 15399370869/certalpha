"""paper_miner 论文/研报→因子提取→RAG 摄入流水线测试 (R21).

覆盖: arXiv Atom 解析 / 本地文件爬取 / 规则提取 / 表达式白名单校验 /
      摄入写笔记+注册 kb_corpus.json / 无 LLM 时规则降级(诚实三态)。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from certalpha.paper_miner import (
    DocMeta, ExtractedFactor, _parse_arxiv_atom, crawl_local,
    _extract_via_rules, validate_expression, ingest_factors,
    _register_to_kb_corpus, _verify_pdf_file, save_pdf_original, run_pipeline,
)

PASS = 0
TOTAL = 0


def ok(cond: bool, name: str):
    global PASS, TOTAL
    TOTAL += 1
    assert cond, f"FAIL: {name}"
    PASS += 1
    print(f"  [PASS] {name}")


def main():
    print("== A. arXiv Atom XML 解析 ==")
    sample_xml = """<?xml version="1.0"?><feed>
<entry>
<title>Factor Momentum and the Momentum of Factors</title>
<summary>We study factor momentum and its interaction with price momentum.</summary>
<id>http://arxiv.org/abs/2501.12345v1</id>
<published>2025-01-15T00:00:00Z</published>
<author><name>Alice Chen</name></author>
<author><name>Bob Li</name></author>
</entry>
<entry>
<title>Momentum Crashes and Market States</title>
<summary>Momentum crashes are related to market volatility.</summary>
<id>http://arxiv.org/abs/2502.54321v2</id>
<published>2025-02-03T00:00:00Z</published>
<author><name>Carol Wang</name></author>
</entry>
</feed>"""
    docs = _parse_arxiv_atom(sample_xml)
    ok(len(docs) == 2, f"A1 解析出 {len(docs)} 篇")
    ok(docs[0].title == "Factor Momentum and the Momentum of Factors",
       f"A2 标题正确: {docs[0].title}")
    ok(docs[0].source_url == "https://arxiv.org/abs/2501.12345",
       f"A3 arXiv ID 解析: {docs[0].source_url}")
    ok(docs[0].published == "2025-01-15", f"A4 日期解析: {docs[0].published}")
    ok(len(docs[0].authors) == 2, "A5 作者列表")
    ok("momentum" in docs[0].abstract.lower(), "A6 摘要解析")

    print("== B. 本地文件爬取 ==")
    with tempfile.TemporaryDirectory() as td:
        # 文本文件
        txt_path = os.path.join(td, "report_01.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("因子：动量因子构建方法。RankIC：0.05。")
        # md 文件
        md_path = os.path.join(td, "note.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# 测试\n\n因子：反转因子，构建方法为过去20日收益率。")
        ldocs = crawl_local(td)
        ok(len(ldocs) == 2, f"B1 爬取到 {len(ldocs)} 个文件")
        txt_doc = [d for d in ldocs if d.title.endswith(".txt")][0]
        ok(txt_doc.source == "local_text", "B2 文本来源标记")
        ok(len(txt_doc.fulltext) > 0, "B3 正文提取")

    print("== C. 规则提取 + 白名单校验 ==")
    doc = DocMeta(title="测试研报", source="test",
                  fulltext="因子：动量因子构建方法。RankIC：0.05。ICIR：0.4。")
    fs = _extract_via_rules(doc.fulltext, doc)
    ok(len(fs) >= 1, f"C1 规则提取到 {len(fs)} 个")
    ok(all(not f.expression for f in fs), "C2 规则提取表达式为空(需人工验证)")
    ok(all(f.validation_error for f in fs), "C3 规则提取验证标记存在(诚实)")

    # 白名单校验
    ok(validate_expression("rank(close/delay(close,21)-1)") == "",
       "C4 合法表达式通过")
    ok("白名单外函数" in validate_expression("evil(close)"),
       "C5 白名单外函数拒绝")
    ok("表达式为空" in validate_expression(""), "C6 空表达式拒绝")
    ok("白名单外函数" in validate_expression("rank(close)-evil(close)"),
       "C7 混合表达式拒绝非法函数")

    print("== D. 摄入: 写笔记 + 注册 kb_corpus ==")
    with tempfile.TemporaryDirectory() as td:
        doc2 = DocMeta(title="动量研究 2025", source="arxiv",
                       source_url="https://arxiv.org/abs/2501.12345",
                       published="2025-01-15", abstract="动量因子研究。",
                       fulltext="因子：动量因子。")
        ef = ExtractedFactor(
            hypothesis="动量因子预测未来收益",
            expression="rank(close/delay(close,20)-1)",
            economic_rationale="动量延续性",
            params={"window": 20},
            source_citation="动量因子延续性强。",
            doc_title="动量研究 2025",
            validation_error="",
        )
        paths = ingest_factors([ef], doc2, notes_dir=td)
        ok(len(paths) == 1, "D1 写入笔记")
        note_path = paths[0]
        ok(os.path.basename(note_path).startswith("papermine_2025-01-15_"),
           f"D2 文件名含日期: {os.path.basename(note_path)}")
        with open(note_path, encoding="utf-8") as f:
            content = f.read()
        ok("动量因子预测未来收益" in content, "D3 笔记含假设")
        ok("rank(close/delay(close,20)-1)" in content, "D4 笔记含表达式")
        ok("**表达式语法检查**: 通过（不代表论文支持或因子有效）" in content
           and "验证**: ✅ 通过" not in content, "D5 语法通过不能写成论文或因子已通过验证")
        # kb_corpus.json 注册
        reg_path = os.path.join(td, "kb_corpus.json")
        ok(os.path.exists(reg_path), "D6 kb_corpus.json 已生成")
        with open(reg_path, encoding="utf-8") as f:
            reg = json.load(f)
        ok(any(e.get("dir") == "." for e in reg.get("dirs", [])),
           "D7 注册表含顶层目录")
        # 验证笔记能被 load_corpus 检索到
        from certalpha.kb_rag import load_corpus
        chunks = load_corpus(td)
        ok(any("动量因子预测未来收益" in c.text for c in chunks),
           "D8 笔记可被 RAG 语料加载")

    print("== E. run_pipeline 全流程(本地, 无 LLM) ==")
    with tempfile.TemporaryDirectory() as td:
        # 造一个源文件目录
        src_dir = os.path.join(td, "src")
        os.makedirs(src_dir)
        with open(os.path.join(src_dir, "paper.txt"), "w", encoding="utf-8") as f:
            f.write("因子：低波动因子，构建方法为过去60日收益率标准差。RankIC：0.03。")
        notes_dir = os.path.join(td, "notes")
        os.makedirs(notes_dir)
        written = run_pipeline(source="local", path=src_dir,
                               notes_dir=notes_dir, use_llm=False)
        ok(len(written) >= 1, f"E1 pipeline 写入 {len(written)} 个笔记")
        if written:
            ok("papermine_" in os.path.basename(written[0]), "E2 笔记命名规范")
        # 空路径
        written_empty = run_pipeline(source="local", path="",
                                     notes_dir=notes_dir, use_llm=False)
        ok(written_empty == [], "E3 空路径返回空")

    print("== F. PDF 原件完整性校验 ==")
    with tempfile.TemporaryDirectory() as td:
        src_pdf = os.path.join(td, "source.pdf")
        with open(src_pdf, "wb") as f:
            f.write(b"%PDF-1.7\n" + b"0" * 2048)
        sha, nbytes = _verify_pdf_file(src_pdf)
        ok(len(sha) == 64 and nbytes > 1000, "F1 PDF magic/大小/SHA256 通过")
        notes = os.path.join(td, "notes")
        doc3 = DocMeta(title="完整性测试", source="local_pdf", source_url=src_pdf)
        saved = save_pdf_original(doc3, notes_dir=notes, strict=True)
        ok(bool(saved) and doc3.pdf_verified and doc3.pdf_sha256 == sha,
           "F2 本地原件复制后回读哈希一致")
        bad = os.path.join(td, "bad.pdf")
        with open(bad, "wb") as f:
            f.write(b"NOT-A-PDF" + b"0" * 2048)
        try:
            _verify_pdf_file(bad)
            ok(False, "F3 伪 PDF 被拒绝")
        except ValueError:
            ok(True, "F3 伪 PDF 被拒绝")

    print(f"\n== 汇总: {PASS} / {TOTAL} ==")
    print(f'{{"passed": {PASS}, "total": {TOTAL}, "status": "pass"}}')
    return 0 if PASS == TOTAL else 1


if __name__ == "__main__":
    sys.exit(main())
