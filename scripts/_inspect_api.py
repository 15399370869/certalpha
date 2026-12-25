"""探索工作台 API 数据内容，为 Streamlit 图表服务提供参考。"""
import json, urllib.request

proxy = urllib.request.ProxyHandler({})
opener = urllib.request.build_opener(proxy)
BASE = "http://127.0.0.1:8600"

def get(path):
    try:
        return json.loads(opener.open(f"{BASE}{path}", timeout=5).read())
    except Exception as e:
        return {"_error": str(e)}

# 1. 最近回测历史
d = get("/api/workspace/history")
print("=== history ===")
rows = d.get("rows", [])
print(f"  total rows: {len(rows)}")
for row in rows[:5]:
    fac = row.get("factor", {})
    print(f"  [{row.get('runId','?')[:20]}] status={row.get('status','')} factor_name={fac.get('name','')}")

# 2. runs 列表
print("\n=== runs detail (latest 3) ===")
run_ids = [r.get("runId") for r in rows[:3] if r.get("runId")]
for rid in run_ids:
    r = get(f"/api/workspace/runs/{rid}")
    print(f"  {rid[:20]}: status={r.get('status')}, "
          f"has_live={'live' in r}, "
          f"has_metrics={'metrics' in r}, "
          f"factor_keys={list(r.get('factor',{}).keys()) if r.get('factor') else 'none'}")

# 3. paper-trading
print("\n=== paper-trading ===")
r = get("/api/workspace/paper-trading")
print(f"  type={type(r).__name__}, value={json.dumps(r, ensure_ascii=False, default=str)[:800]}")

# 4. strategies list
print("\n=== strategies ===")
r = get("/api/workspace/strategies/list")
print(f"  type={type(r).__name__}, value={json.dumps(r, ensure_ascii=False, default=str)[:800]}")