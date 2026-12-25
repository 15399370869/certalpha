"""Inspect PIT test results."""
import json

r = json.loads(open("certalpha_runs/finance_rag_v1/pit_test_diag.json", "rb").read())
fix = json.loads(open("certalpha_runs/finance_rag_v1/pit_test_fixture.json", "rb").read())

print("=== PIT Filter Records ===")
for rec in r["pit_filter_records"]:
    print(f"  {rec['query_id']}: as_of={rec['as_of']}, total={rec['total_chunks']}, "
          f"pit_removed={rec['pit_removed']}, by={rec['pit_removed_by_field']}, "
          f"final={rec['final_k']}, reason={rec['zero_reason'][:70] if rec['zero_reason'] else 'None'}")

print("\n=== Results ===")
for res in r["results"]:
    q = next(q for q in fix["queries"] if q["id"] == res["query_id"])
    expected = q.get("expected_doc")
    match_str = "MATCH" if expected and expected in res["retrieved_docs"] else (
        "NO MATCH" if expected else "ABSTAIN")
    print(f"  {res['query_id']}: abstained={res['abstained']}, "
          f"expected={expected}, got={res['retrieved_docs']}, "
          f"match={match_str}, reason={res['abstain_reason'][:60] if res['abstain_reason'] else ''}")