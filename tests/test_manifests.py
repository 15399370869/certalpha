"""P0 任务4 / E-09: 数据 manifest 必须 hash 文件内容(防内容替换).

M1 内容哈希: 同内容两次 hash 一致
M2 内容篡改: 改一行内容 → hash 必变(旧实现仅 hash 文件名则不变)
M3 多文件聚合: 新增文件 → hash 变
M4 membership cache 子目录也计入(非仅根目录 csv)
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.manifests import data_manifest_hash

results = []
def check(name, ok):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)

# ---- M1 内容哈希稳定 ----
with tempfile.TemporaryDirectory() as td:
    p = Path(td)
    (p / "exp1.csv").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    (p / "exp2.csv").write_text("x,y\n5,6\n", encoding="utf-8")
    h1 = data_manifest_hash(p)
    h2 = data_manifest_hash(p)
    check("M1 同内容两次 hash 一致", h1 == h2 and len(h1) == 64)
    # ---- M2 内容篡改 → hash 变 ----
    (p / "exp1.csv").write_text("a,b\n1,2\n99,99\n", encoding="utf-8")  # 改一行内容
    h3 = data_manifest_hash(p)
    check("M2 内容篡改后 hash 必变", h3 != h1)
    # ---- M3 新增文件 → hash 变 ----
    (p / "exp3.csv").write_text("p,q\n7,8\n", encoding="utf-8")
    h4 = data_manifest_hash(p)
    check("M3 新增数据文件后 hash 变", h4 != h3)
    # ---- M4 子目录(membership cache)也计入 ----
    sub = p / "pit_cache"
    sub.mkdir()
    (sub / "membership.csv").write_text("date,code,weight\n2024-01-01,000001,1.0\n",
                                        encoding="utf-8")
    h5 = data_manifest_hash(p)
    check("M4 子目录 membership cache 计入 → hash 变", h5 != h4)
    # ---- M5 子目录内容篡改同样被捕获 ----
    (sub / "membership.csv").write_text("date,code,weight\n2024-01-01,999999,9.9\n",
                                        encoding="utf-8")
    h6 = data_manifest_hash(p)
    check("M5 子目录内容篡改被捕获", h6 != h5)

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
