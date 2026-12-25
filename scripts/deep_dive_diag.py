"""Deep-dive into diagnostic report."""
import json
from pathlib import Path

fix = json.loads(Path("certalpha_runs/finance_rag_v1/rag_evidence_v1_tmp_fix.json").read_bytes())
r = json.loads(Path("certalpha_runs/finance_rag_v1/diag_report.json").read_bytes())

# Check PIT filter records
print("=== PIT Filter Records ===")
for rec in r["pit_filter_records"][:10]:
    print(f"  {rec['query_id']}: as_of={rec['as_of']}, total={rec['total_chunks']}, removed={rec['pit_removed']}, zero_reason={rec['zero_reason'][:60] if rec['zero_reason'] else 'None'}")

# Check what expected_docs exist in fixture
print("\n=== Fixture query expected_docs ===")
for q in fix["queries"]:
    has_plural = "expected_docs" in q
    has_singular = "expected_doc" in q
    docs = q.get("expected_docs", q.get("expected_doc", []))
    if not has_plural:
        print(f"  {q['id']}: MISSING expected_docs! has expected_doc={has_singular}, val={q.get('expected_doc', 'N/A')}")

# Check non-abstained recall calculation
print("\n=== Non-abstained results ===")
for res in r["results"]:
    if not res["abstained"]:
        # Find corresponding query in fixture
        match_q = next((q for q in fix["queries"] if q["id"] == res["query_id"]), None)
        if match_q:
            expected = match_q.get("expected_docs", [match_q.get("expected_doc", "")])
            actual = res["retrieved_docs"]
            overlap = [d for d in expected if d in actual]
            if overlap:
                print(f"  {res['query_id']}: MATCH docs={overlap}")
            else:
                print(f"  {res['query_id']}: expected={expected}, got={actual}")