"""Check abstention accuracy issue."""
import json

r = json.load(open("certalpha_runs/finance_rag_v1/diag_report.json", "rb"))
fix = json.loads(open("certalpha_runs/finance_rag_v1/rag_evidence_v1_tmp_fix.json", "rb").read())

# Check which abstentions are wrong
abstain_wrong = [x for x in r["results"] if x["abstained"] != True]
print(f"Queries that should have abstained but didn't: {len(abstain_wrong)}")
for x in abstain_wrong:
    q = next((q for q in fix["queries"] if q["id"] == x["query_id"]), None)
    print(f"  {x['query_id']}: expect_abstain={q.get('expect_abstain','MISSING')}, abstained={x['abstained']}, reason={x['abstain_reason'][:60]}")

# Check which non-abstentions are wrong
non_abstain_wrong = [x for x in r["results"] if x["abstained"] != False]
print(f"\nQueries that should NOT have abstained but did: {len(non_abstain_wrong)}")
for x in non_abstain_wrong:
    q = next((q for q in fix["queries"] if q["id"] == x["query_id"]), None)
    print(f"  {x['query_id']}: expect_abstain={q.get('expect_abstain','MISSING')}, abstained={x['abstained']}, reason={x['abstain_reason'][:60]}")