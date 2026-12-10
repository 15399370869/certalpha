import json
from pathlib import Path

fix = json.loads(Path("certalpha_runs/finance_rag_v1/rag_evidence_v1_tmp_fix.json").read_bytes())
docs = fix["documents"]
print(f"Documents: {len(docs)}, Queries: {len(fix['queries'])}")
ok = all(len(d.get("content_sha256", "")) == 64 for d in docs)
print(f"All sha256 valid: {ok}")
for d in docs:
    if len(d.get("content_sha256", "")) != 64:
        print(f"  BAD: {d['doc']} -> {d.get('content_sha256', 'MISSING')}")
        ok = False
if ok:
    print("Fixture verified OK")