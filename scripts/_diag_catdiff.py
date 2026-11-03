# -*- coding: utf-8 -*-
"""跨进程 CatBoost canonical dump 漂移定位: python _diag_catdiff.py a.json b.json"""
import json
import sys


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
            for i, (u, v) in enumerate(zip(x, z)):
                rec(u, v, f"{p}[{i}]")
        else:
            if x != z:
                hits.append(("VAL", p, repr(x)[:60], repr(z)[:60]))
    rec(pa, pb, path)
    return hits


a, b = (json.loads(open(p, encoding="utf-8").read()) for p in sys.argv[1:3])
meta_a = a.pop("meta", {}); meta_b = b.pop("meta", {})
(mi_a, mi_b) = (a.get("model_info", {}), b.get("model_info", {}))
ga, gb = mi_a.pop("model_guid", None), mi_b.pop("model_guid", None)
print("guid 不同(已知):", ga != gb)
print("meta 字段:", sorted(meta_a.keys()), "| 相等:", meta_a == meta_b)
for h in walk(a, b)[:60]:
    print(h)
print("剥 meta+guid 后剩余 diff 数:", len(walk(a, b)))
