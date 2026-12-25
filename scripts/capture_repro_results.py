import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""优化意见#4: 跑 repro_gf_dl 六个复现脚本, 把 [tag] k=v 输出落成 results/gfNN_result.json。

此前卡片声称"烟雾测试通过"但没有机器可读工件, 与 data/exp_*_result.json 纪律不一致。
"""
import subprocess, sys, os, re, json, datetime

REPRO = _ca_path('CERTALPHA_WS_ROOT', r"\data\repro_gf_dl")
OUT = os.path.join(REPRO, "results")
os.makedirs(OUT, exist_ok=True)

scripts = ["gf01_risk_neutral_dnn", "gf02_fundamental_enhance",
           "gf03_trend_rnn_filter", "gf04_alpha_remine",
           "gf05_hf_factor_mining", "gf06_index_enhance"]
kv = re.compile(r"(\w+)=([-\w.+/]+)")

summary = {"updated": datetime.datetime.now().isoformat(timespec="seconds"),
           "env": f"python {sys.version.split()[0]}, torch cpu", "scripts": {}}
for name in scripts:
    r = subprocess.run([sys.executable, os.path.join(REPRO, name + ".py")],
                       capture_output=True, text=True, timeout=900,
                       cwd=REPRO, encoding="utf-8", errors="replace")
    out = r.stdout
    metrics, notes = {}, []
    for line in out.splitlines():
        line = line.strip()
        m = re.match(r"\[([\w./]+)\]\s*(.*)", line)
        if m:
            tag, rest = m.group(1), m.group(2)
            d = {}
            for k, v in kv.findall(rest):
                try:
                    d[k] = float(v) if "." in v or "-" in v.lstrip("-") and not v.startswith("0x") else int(v)
                except ValueError:
                    d[k] = v
            metrics[tag] = d
        elif line.startswith("gf"):
            notes.append(line)
    result = {"ok": r.returncode == 0,
              "metrics": metrics, "notes": notes,
              "stderr_tail": r.stderr[-400:] if r.returncode else ""}
    json.dump(result, open(os.path.join(OUT, name.split("_")[0] + "_result.json"),
                           "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    summary["scripts"][name] = {"ok": result["ok"],
                                "metric_tags": list(metrics)}
    print(name, "OK" if result["ok"] else "FAIL",
          "| tags:", list(metrics))

json.dump(summary, open(os.path.join(OUT, "_summary.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
print("results ->", OUT)
