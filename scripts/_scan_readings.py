# -*- coding: utf-8 -*-
"""扫描 run 工件中 9 项新读数的实测值."""
import json
import re
import sys
from pathlib import Path

PATS = ("padded", "halflife", "autocorr", "survivor", "budget_ratio",
        "out_of_frozen", "n_out_of", "ic_decay", "breakeven", "premium",
        "pvalue", "curve_shape", "frozen_shortlist")

for rid in sys.argv[1:] or ["ws_20260905_133856_516f5b", "ws_20260905_152910_1a0022"]:
    d = Path("certalpha_runs/workspace") / rid
    print("==", rid)
    for f in sorted(d.glob("*")):
        if f.suffix not in (".jsonl", ".json", ".md"):
            continue
        s = f.read_text(encoding="utf-8", errors="ignore")
        for pat in PATS:
            for m in re.finditer(r'"[A-Za-z_]*' + pat + r'[A-Za-z_]*"\s*:\s*[^,\}\]]+', s):
                print(f"  {f.name}: {m.group(0)[:110]}")
