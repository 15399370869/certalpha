"""Check diagnostic eval results."""
import json

r = json.load(open("certalpha_runs/finance_rag_v1/diag_report.json", "rb"))
print(f"Report: recall={r['recall_at_k']}, mrr={r['mrr']}, abstention_acc={r['abstention_accuracy']}")
print(f"temporal_leakage={r['temporal_leakage_count']}, PIT_avg={r['pit_filter_avg_pct']}%")

# Count non-abstained
non_abstained = [x for x in r["results"] if not x["abstained"]]
abstained = [x for x in r["results"] if x["abstained"]]
print(f"Non-abstained: {len(non_abstained)}, Abstained: {len(abstained)}")

# Check non-abstained results
for x in non_abstained[:5]:
    print(f"  {x['query_id']}: docs={x['retrieved_docs']}, citations={x['citations']}")

# Check a few abstained reasons
for x in abstained[:5]:
    print(f"  {x['query_id']}: reason={x['abstain_reason'][:100]}")