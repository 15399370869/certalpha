import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""诊断: CatBoost canonical JSON dump 为何每次不同 (meta 已剔)。"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

sys.path.insert(0, _ca_path('CERTALPHA_WS_ROOT', r"\wt_r20"))

rng = np.random.default_rng(7)
X = rng.normal(size=(2000, 5))
y = rng.normal(size=2000)


def dump():
    m = CatBoostRegressor(loss_function="RMSE", depth=4, iterations=20, thread_count=1,
                          random_seed=42, allow_writing_files=False, verbose=False)
    m.fit(X, y)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "m.json"
        m.save_model(f, format="json")
        return json.loads(f.read_text(encoding="utf-8"))


a, b = dump(), dump()
print("含 meta 相同:", json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True))
print("meta keys:", list((a.get("meta") or {}).keys()))
a2 = {k: v for k, v in a.items() if k != "meta"}
b2 = {k: v for k, v in b.items() if k != "meta"}


def walk(pa, pb, path=""):
    hits = []

    def rec(x, z, p):
        if type(x) is not type(z):
            hits.append(("TYPE", p)); return
        if isinstance(x, dict):
            for k in sorted(set(x) | set(z)):
                if k not in x or k not in z:
                    hits.append(("KEYONLY", p + "/" + k))
                else:
                    rec(x[k], z[k], p + "/" + k)
        elif isinstance(x, list):
            if len(x) != len(z):
                hits.append(("LEN", p)); return
            for i, (u, v_) in enumerate(zip(x, z)):
                rec(u, v_, f"{p}[{i}]")
        else:
            if x != z:
                hits.append(("VAL", p, repr(x)[:50], repr(z)[:50]))
    rec(pa, pb, path)
    return hits


for h in walk(a2, b2)[:40]:
    print(h)
print("— diff 总数(截40):", len(walk(a2, b2)))
