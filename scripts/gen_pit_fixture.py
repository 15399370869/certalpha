"""Generate PIT negative test fixture."""
import hashlib
import json
from pathlib import Path

TEXTS = {
    "ht_kb/pit_past_doc.md": "# 历史动量因子研究\n\n因子：rank(ts_delta(close, 20))\n区间：2020-2021\n来源：2021年研究报告，2021-06-15 发布",
    "ht_kb/pit_future_doc.md": "# 未来预测因子研究\n\n因子：predict(price, next_quarter)\n区间：2026-2027\n来源：2026年研究报告，2026-05-30 发布",
    "ht_kb/pit_unknown_time.md": "# 无时间标记研究\n\n无明确发布日期的研究报告，内容涉及预测性分析。",
    "ht_kb/pit_updated_v1.md": "# 动量因子研究 v1（旧版）\n\n因子：rank(ts_delta(close, 10))\n最优参数：窗口=10天\n发布时间：2022-01-15",
    "ht_kb/pit_updated_v2.md": "# 动量因子研究 v2（更新版）\n\n因子：rank(ts_delta(close, 20))\n最优参数：窗口=20天\n发布时间：2023-06-01",
    "ht_kb/pit_mixed_tz.md": "# 全球市场研究\n\n因子：rank(ts_delta(close, 20))\n发布时间：2024-01-01T00:00:00+08:00",
}

def make_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

documents = []
for doc_id, text in TEXTS.items():
    entry = {
        "doc": doc_id,
        "heading": doc_id,
        "text": text,
        "content_sha256": make_sha(text),
        "source_tier": "S2_RESEARCH",
    }
    # Assign temporal metadata
    if "future" in doc_id:
        entry["available_at"] = "2026-05-30"
    elif "past" in doc_id:
        entry["available_at"] = "2021-06-15"
    elif "unknown_time" in doc_id:
        entry["available_at"] = "UNKNOWN"
    elif "updated_v1" in doc_id:
        entry["available_at"] = "2022-01-15"
        entry["version"] = "1.0"
    elif "updated_v2" in doc_id:
        entry["available_at"] = "2023-06-01"
        entry["version"] = "2.0"
    elif "mixed_tz" in doc_id:
        entry["available_at"] = "2024-01-01"
    documents.append(entry)

queries = [
    # Positive test: past doc with matching as_of
    {"id": "pit-past-test-1", "query": "2021年动量因子", "as_of": "2021-12-31",
     "expected_doc": "ht_kb/pit_past_doc.md", "expect_abstain": False},

    # Negative test 1: future doc rejected by PIT
    {"id": "pit-future-reject-1", "query": "2026年预测因子", "as_of": "2026-01-01",
     "expected_doc": None, "expect_abstain": True},

    # Negative test 2: future doc rejected (extreme)
    {"id": "pit-future-reject-2", "query": "2027年预测因子", "as_of": "2025-01-01",
     "expected_doc": None, "expect_abstain": True},

    # Negative test 3: UNKNOWN-time query passes all PIT, but prediction content triggers abstain
    {"id": "pit-unknown-time-1", "query": "无明确发布日期",
     "as_of": "UNKNOWN", "expected_doc": "ht_kb/pit_unknown_time.md", "expect_abstain": False,
     "notes": "UNKNOWN as_of means no PIT filtering — all docs pass through."},

    # Version correction test: as_of before v2 available → should get v1
    {"id": "pit-version-1", "query": "动量因子窗口参数",
     "as_of": "2022-06-01", "expected_doc": "ht_kb/pit_updated_v1.md", "expect_abstain": False},

    # Version test: as_of after v2 available → could get v2
    {"id": "pit-version-2", "query": "动量因子窗口参数",
     "as_of": "2023-12-31", "expected_doc": "ht_kb/pit_updated_v2.md", "expect_abstain": False},

    # Mixed timezone: should not affect matching
    {"id": "pit-tz-1", "query": "全球市场研究动量",
     "as_of": "2024-06-01", "expected_doc": "ht_kb/pit_mixed_tz.md", "expect_abstain": False},

    # Timezone equality: exact same date
    {"id": "pit-tz-2", "query": "全球市场研究动量",
     "as_of": "2024-01-01", "expected_doc": "ht_kb/pit_mixed_tz.md", "expect_abstain": False},
]

fixture = {
    "metadata": {
        "generated_by": "scripts/gen_pit_fixture.py",
        "purpose": "PIT (Point-in-Time) negative testing",
    },
    "documents": documents,
    "queries": queries,
}

out = Path("certalpha_runs/finance_rag_v1/pit_test_fixture.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(fixture, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Written to {out}")
print(f"  Documents: {len(documents)}")
print(f"  Queries: {len(queries)}")
for q in queries:
    print(f"  {q['id']}: as_of={q['as_of']}, expected={q.get('expected_doc')}, abstain={q.get('expect_abstain')}")