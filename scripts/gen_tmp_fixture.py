#!/usr/bin/env python3
"""Generate tmp fixture with real content_sha256."""
import hashlib
import json
from pathlib import Path

def main():
    src = Path("tests/fixtures/rag_evidence_v1.json")
    data = json.loads(src.read_text(encoding="utf-8"))

    for doc in data["documents"]:
        text = doc["text"]
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        doc["content_sha256"] = sha
        doc["source_tier"] = "S1_SYNTHETIC"

    out = Path("certalpha_runs/finance_rag_v1/rag_evidence_v1_tmp_fix.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(data['documents'])} docs, {len(data['queries'])} queries")
    for doc in data["documents"]:
        print(f"  {doc['doc']}: {doc['content_sha256'][:16]}...")

if __name__ == "__main__":
    main()