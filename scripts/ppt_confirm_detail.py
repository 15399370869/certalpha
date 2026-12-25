# -*- coding: utf-8 -*-
"""confirm 层逐个明细: 从各 run report_snapshot 提取五项指标."""
import json
from pathlib import Path

rows = []
for l in open("certalpha_runs/workspace/history.jsonl", encoding="utf-8"):
    x = json.loads(l)
    if x.get("kind") != "confirm":
        continue
    rid = x.get("runId")
    p = Path(f"certalpha_runs/workspace/{rid}/report_snapshot.json")
    if not p.exists():
        continue
    try:
        m = json.loads(p.read_text(encoding="utf-8")).get("metrics", {}) or {}
    except Exception:
        continue
    if m.get("wf_icir") is None and m.get("dsr") is None:
        continue
    f = x.get("factor")
    fs = (f.get("expr", "") if isinstance(f, dict) else str(f or ""))
    rows.append({"run": rid, "status": x.get("status"),
                 "rankic": m.get("rankic"), "icir": m.get("icir"),
                 "wf_icir": m.get("wf_icir"), "dsr": m.get("dsr"), "pbo": m.get("pbo"),
                 "holdout_ic": m.get("holdout_mean_ic"), "sharpe": m.get("sharpe"),
                 "expr": fs[:70]})
Path("certalpha_runs/ppt_confirm_detail.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
for r in rows:
    print(r["run"][-6:], r["status"], "| IC", r["rankic"], "ICIR", r["icir"], "wf", r["wf_icir"],
          "DSR", r["dsr"], "PBO", r["pbo"], "ho", r["holdout_ic"], "|", r["expr"][:44])
