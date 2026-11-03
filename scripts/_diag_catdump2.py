# -*- coding: utf-8 -*-
"""跨进程 CatBoost canonical dump diff: python _diag_catdump2.py <out.json>"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

rng = np.random.default_rng(7)
X = rng.normal(size=(2000, 5))
y = rng.normal(size=2000)
m = CatBoostRegressor(loss_function="RMSE", depth=4, iterations=20, thread_count=1,
                      random_seed=42, allow_writing_files=False, verbose=False)
m.fit(X, y)
with tempfile.TemporaryDirectory() as tmp:
    f = Path(tmp) / "m.json"
    m.save_model(f, format="json")
    j = json.loads(f.read_text(encoding="utf-8"))
Path(sys.argv[1]).write_text(json.dumps(j, sort_keys=True, ensure_ascii=False),
                             encoding="utf-8")
print("dumped", sys.argv[1])
