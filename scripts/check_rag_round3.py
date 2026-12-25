"""Paired development probes. All questions omit titles, original excerpts and answers."""
import argparse
import json
from pathlib import Path
import sys
import unicodedata
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha._paths import NOTES_DIR
from certalpha.rag_evidence import build_evidence_packet, get_index
from certalpha.rag_answer_scope import bounded_answer

AT = "2026-12-10T00:00:00+08:00"
MOM = "05b62cc7"
INTRA = "755b6eda"
CASES = [
    ("有哪些文献研究因子动量和股票动量？", AT, MOM, "title"),
    ("有哪些论文讨论日内规律与股票收益？", AT, INTRA, "title"),
    ("因子动量和股票动量研究的样本包含多少个因子？", AT, MOM, "sample"),
    ("有哪些文献研究债券流动性和股票动量？", AT, None, "empty"),
    ("有哪些文献研究因子动量和股票动量？", "2026-11-02T00:00:00+08:00", None, "empty"),
    ("因子动量和股票动量研究的样本包含多少只股票？", AT, MOM, "no_count"),
]


def evaluate(check_chat=False):
    ix = get_index(NOTES_DIR)
    rows = []
    for q, when, target, kind in CASES:
        p = build_evidence_packet(q, ix, as_of=when)
        entries = p["entries"]
        matches = [e for e in entries if target and e["doc"].startswith("papermine_original_"+target)]
        e = matches[0] if matches else {}
        answer = bounded_answer(q, entries)
        pdf_pages = []
        if kind == "sample" and e.get("retrieval_confidence") == "sample_quote":
            def norm(s):
                return " ".join(unicodedata.normalize("NFKC", s).split())
            pdf_name = "original_" + e["doc"].removeprefix("papermine_original_").removesuffix(".md") + ".pdf"
            with pymupdf.open(Path(NOTES_DIR) / "rag_pdfs" / pdf_name) as pdf:
                pdf_pages = [i for i,page in enumerate(pdf,1) if norm(e["excerpt"]) in norm(page.get_text())]
        quotes_ok = all((Path(NOTES_DIR)/item["doc"]).read_bytes().decode("utf8")[f["char_start"]:f["char_end"]] == f["text"]
                        for item in entries for f in item["fragments"])
        if kind == "empty":
            ok = not entries
        elif kind == "no_count":
            ok = not entries or (answer is not None and "不能确认样本数量" in answer)
        elif kind == "sample":
            ok = (e.get("retrieval_confidence") == "sample_quote" and "sample of 72 factors" in e["excerpt"]
                  and e.get("sample_size") == {"value":"72","unit":"factors"}
                  and len(pdf_pages) == 1 and answer is not None and "72 个因子" in answer)
        else:
            ok = e.get("retrieval_confidence") == "topic_title" and answer is not None
        chat_status = None
        if check_chat:
            from certalpha.research_chat import ChatSession
            class OfflineClient:
                def chat(self, *args, **kwargs):
                    raise AssertionError("Unexpected provider call")
            events = []
            session = ChatSession(OfflineClient(), verbose=False, on_event=events.append, as_of=when)
            displayed = session.send(q)
            event = next((r for r in events if r.get("type") == "pit_evidence"), {})
            chat_status = event.get("status")
            if entries:
                ok &= (displayed == answer and chat_status == "found"
                       and event["docs"] == p["retrieved_docs"])
                if kind == "sample":
                    ok &= any(r.get("sample_size") == {"value":"72","unit":"factors"}
                              for r in event.get("entries",[]))
            else:
                ok &= bool(displayed) and chat_status == "rejected"
        rows.append(dict(question=q, as_of=when, expected=kind, docs=p["retrieved_docs"], chat_status=chat_status,
                    mode=e.get("retrieval_confidence"), answer=answer, offsets_ok=quotes_ok, pdf_pages=pdf_pages,
                    passed=bool(ok and quotes_ok and all(not r["permissions"]["formal_claim_support"] for r in entries))))
    return dict(corpus_version=ix.corpus_version, cases=rows, passed=sum(r["passed"] for r in rows), total=len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chat", action="store_true", help="verify ChatSession with provider calls disabled")
    args = ap.parse_args()
    report = evaluate(args.chat)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(report["passed"], "/", report["total"], report["corpus_version"])
    sys.exit(0 if report["passed"] == report["total"] else 1)
