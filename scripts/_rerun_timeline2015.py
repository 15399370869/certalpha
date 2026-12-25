import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# 时间轴切割重跑器(2026-09-08 用户令): 挖掘段 2015-01~2023-08 + PIT 池
# 与 _rerun_survivorship.py 同四因子表达式; 差异 = 新时间轴(预筛路径
# 硬截断 MINING_END=2023-08-31, 由代码守卫自动生效) + 按日 PIT mask。
# 三组拆解(五开关纪律):
#   B25 = zz1000 幸存池 + PIT mask + 冲击成本
#   D25 = zz1000 幸存池 + PIT mask + 无冲击(CERTALPHA_NO_IMPACT=1)
#   C25 = zz1000_pit_plus_delisted_2015 存续偏误调整池 + 冲击
# 冲击虚增 = B25 - D25; 幸存者虚增 = B25 - C25 (同窗同表达式, 唯一差=池)
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(_ca_repo(''))
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
WORKDIR = str(ROOT / "certalpha_runs" / "timeline_2015")
Path(WORKDIR).mkdir(parents=True, exist_ok=True)

# 与 _rerun_survivorship.py 逐字相同的表达式
FACTORS = {
    "E4_三合一复合_T15":
        "rank(-ts_mean((high-close)/(high-low+0.01),10) - ts_mean(corr(volume,close,10),10) - ts_std(close/ts_mean(close,20)-1,20))",
    "B2_背离平滑10_T15":
        "rank(-ts_mean(corr(volume,close,5),10))",
    "R20×背离复合_T15":
        "rank(-(close/delay(close,20)-1) - corr(volume,close,20))",
    "复合跨风格_R24x池A_v3_T15":
        "rank(rank(ts_mean(rank(-corr(volume,close,20)),5)) + rank(ts_mean(rank(-corr(volume,close,20)),60)) + rank(rank(-ts_std(close/delay(close,1)-1,20))) + rank(ts_mean(rank(-ts_delta(close,5)/ts_std(close,5)),5)) + rank(rank((close/ts_mean(close,5)-close/ts_mean(close,20)) - (ts_std(volume,10)/ts_mean(volume,10)))) + rank(rank(-ema(corr(volume,close,3), 10))) + rank(rank(-ts_mean(corr(volume,close,3), 20))) + rank(rank(-ema(corr(volume,close,10), 10))) + rank(rank((close/ts_mean(close,5)-close/ts_mean(close,20)) - (ts_std(volume,5)/ts_mean(volume,5)))) + rank(rank(-ema(corr(amount,close,5), 10))) + rank(rank(-(ts_std(volume,20)/ts_mean(volume,20)))))",
}

GROUPS = {
    "B25": {"universe": "zz1000", "env": {}},
    "D25": {"universe": "zz1000", "env": {"CERTALPHA_NO_IMPACT": "1"}},
    "C25": {"universe": "zz1000_pit_plus_delisted_2015", "env": {}},
}


def run_one(fid: str, expr: str, grp: dict):
    cmd = [PY, str(ROOT / "scripts" / "_ws_run_factor.py"),
           "--mode", "prescreen", "--factor-id", fid, "--name", fid,
           "--expression", expr, "--workdir", grp["_outdir"],
           "--data-source", "akshare", "--universe", grp["universe"],
           "--start-date", "20150101", "--end-date", "20260905"]
    env = dict(os.environ)
    env.update(grp["env"])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600,
                       encoding="utf-8", errors="replace", env=env)
    line = None
    for ln in (p.stdout or "").splitlines():
        if ln.startswith("##WS_RESULT##"):
            line = json.loads(ln[len("##WS_RESULT##"):].strip())
    if line is None:
        line = {"factor_id": fid, "error": (p.stderr or "")[-400:]}
    with Path(grp["_out"]).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    m = line.get("metrics") or {}
    print(f"[{grp['_tag']}] {fid}: rankic={m.get('rankic')} icir={m.get('icir')} "
          f"plat_ann={m.get('plat_ann_ret')} sharpe={m.get('plat_sharpe')} "
          f"trunc={line.get('data', {}).get('mining_truncated_at')}", flush=True)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "B25"
    assert tag in GROUPS, f"tag∈{list(GROUPS)}"
    grp = GROUPS[tag]
    grp["_tag"] = tag
    grp["_out"] = str(Path(WORKDIR) / f"timeline_results_{tag}.jsonl")
    grp["_outdir"] = str(Path(WORKDIR) / f"run_{tag}")
    Path(grp["_outdir"]).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    from certalpha.panel_loader import build_panel
    _cache = (_ca_path('CERTALPHA_WS_ROOT', r"\data\akshare_cache\zz1000")
              if grp["universe"] == "zz1000"
              else _ca_path('CERTALPHA_WS_ROOT', r"\data\akshare_cache\zz1000_pit_plus_delisted_2015"))
    _b = build_panel(_cache)
    guard_min = 1150 if "delisted" in _cache else 900
    if len(_b.codes) < guard_min:
        print(f"[GUARD] 面板仅 {len(_b.codes)} 只(<{guard_min}), 拒绝开跑", flush=True)
        sys.exit(2)
    print(f"[GUARD] {tag} 面板 {grp['universe']}: {len(_b.codes)} 只通过质检, 开跑", flush=True)
    for fid, expr in FACTORS.items():
        if Path(grp["_out"]).exists():  # 断点续传
            done = {json.loads(l).get("factor_id")
                    for l in Path(grp["_out"]).read_text(encoding="utf-8").splitlines()}
            if fid in done:
                print(f"[skip] {fid} 已完成", flush=True)
                continue
        try:
            run_one(fid, expr, grp)
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {fid}: {e}", flush=True)
    print(f"TIMELINE_{tag}_DONE", flush=True)
