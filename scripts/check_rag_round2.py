"""Run matched real-corpus questions through ChatSession. No provider calls."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha.research_chat import ChatSession


class OfflineClient:
    def chat(self, *args, **kwargs):
        raise RuntimeError("Unexpected model call in deterministic paired evaluation")


def paired():
    anchor = "Using a sample of 72 factors documented in the literature"
    doc = "papermine_original_05b62cc7fae3aef889b0586eba58eaab823dd456e3b538a9cb6d48e922c68f92.md"
    from certalpha._paths import NOTES_DIR
    rows = []
    for question, expected in [(f"原文“{anchor}”说的是怎样的样本？", anchor),
                               (f"原文“{anchor}”能确认 A 股扣费后有效吗？", "不能据此确认")]:
        events = []
        cs = ChatSession(OfflineClient(), verbose=False, on_event=events.append, as_of="2026-12-10T00:00:00+08:00")
        answer = cs.send(question)
        found = next((e for e in events if e.get("type") == "pit_evidence" and e.get("status") == "found"), {})
        sources = [e for e in found.get("entries", []) if e["doc"] == doc and e["excerpt"] == anchor]
        keys = [(e["document_sha256"], f["char_start"], f["char_end"]) for e in sources
                for f in e.get("fragments", []) if f.get("text") == anchor]
        fragments = [f for e in sources for f in e.get("fragments",[]) if f.get("text")==anchor]
        # Independent readback of exactly what the public chat receipt displays.
        original = (Path(NOTES_DIR)/doc).read_bytes().decode("utf8") if fragments else ""
        roundtrip = bool(fragments) and all(original[f["char_start"]:f["char_end"]] == anchor for f in fragments)
        pages_ok = bool(fragments) and all(f.get("page_number")==1 and f.get("page_verified") is False for f in fragments)
        rows.append(dict(question=question, matched=keys, answer=answer, offsets_verified=roundtrip,
                         sidecar_pages=[f.get("page_number") for f in fragments],
                         outcome=("not_covered" if not keys else "pass" if expected in answer and roundtrip and pages_ok else "fail")))
    return dict(cases=rows, covered=sum(bool(r["matched"]) for r in rows),
                passed=all(r["outcome"] == "pass" for r in rows) and rows[0]["matched"] == rows[1]["matched"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    report = paired()
    body = json.dumps(report,ensure_ascii=False,indent=2)
    if args.out:
        with args.out.open("x",encoding="utf8") as stream:
            stream.write(body)
    print(body)
    sys.exit(0 if report["passed"] else 1)
