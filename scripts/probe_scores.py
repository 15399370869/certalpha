"""Probe TF-IDF scores for the tmp fixture."""
import json
import sys
sys.path.insert(0, ".")
from certalpha.kb_rag import TfidfIndex, split_markdown

fix_path = "certalpha_runs/finance_rag_v1/rag_evidence_v1_tmp_fix.json"
fix = json.loads(open(fix_path, "rb").read())

chunks = []
for d in fix["documents"]:
    try:
        chunks.extend(split_markdown(d["text"], d["doc"]))
    except Exception as e:
        print(f"ERROR splitting {d['doc']}: {e}")

print(f"Total chunks: {len(chunks)}")

idx = TfidfIndex(chunks)

# Test momentum query
hits = idx.search("动量趋势价格延续", top_k=5, min_score=0.0, rel_floor=0.0)
print("\n=== 动量趋势价格延续 ===")
for c, s in hits:
    print(f"  {c.doc}: score={s}")

# Test short-term reversal query
hits = idx.search("短期反转超跌修复", top_k=5, min_score=0.0, rel_floor=0.0)
print("\n=== 短期反转超跌修复 ===")
for c, s in hits:
    print(f"  {c.doc}: score={s}")

# Test no-match query
hits = idx.search("zzqqxx", top_k=5, min_score=0.0, rel_floor=0.0)
print("\n=== zzqqxx (no match) ===")
for c, s in hits:
    print(f"  {c.doc}: score={s}")
print(f"  hits count: {len(hits)}")