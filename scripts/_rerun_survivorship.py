import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# F1 幸存者偏差实测: 合并面板(1000幸存+257退市)重跑同四因子
# 与 zz1000_rerun 唯一差异 = 股票池; 同表达式/同区间/同口径 → 逐位差即偏差
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(_ca_repo(''))
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
WORKDIR = str(ROOT / "certalpha_runs" / "survivorship_stress")
Path(WORKDIR).mkdir(parents=True, exist_ok=True)

# 与 _rerun_zz1000.py 逐字相同的表达式
FACTORS = {
    "E4_三合一复合_SURV":
        "rank(-ts_mean((high-close)/(high-low+0.01),10) - ts_mean(corr(volume,close,10),10) - ts_std(close/ts_mean(close,20)-1,20))",
    "B2_背离平滑10_SURV":
        "rank(-ts_mean(corr(volume,close,5),10))",
    "R20×背离复合_SURV":
        "rank(-(close/delay(close,20)-1) - corr(volume,close,20))",
    "复合跨风格_R24x池A_v3_SURV":
        "rank(rank(ts_mean(rank(-corr(volume,close,20)),5)) + rank(ts_mean(rank(-corr(volume,close,20)),60)) + rank(rank(-ts_std(close/delay(close,1)-1,20))) + rank(ts_mean(rank(-ts_delta(close,5)/ts_std(close,5)),5)) + rank(rank((close/ts_mean(close,5)-close/ts_mean(close,20)) - (ts_std(volume,10)/ts_mean(volume,10)))) + rank(rank(-ema(corr(volume,close,3), 10))) + rank(rank(-ts_mean(corr(volume,close,3), 20))) + rank(rank(-ema(corr(volume,close,10), 10))) + rank(rank((close/ts_mean(close,5)-close/ts_mean(close,20)) - (ts_std(volume,5)/ts_mean(volume,5)))) + rank(rank(-ema(corr(amount,close,5), 10))) + rank(rank(-(ts_std(volume,20)/ts_mean(volume,20)))))",
}

out_fp = Path(WORKDIR) / "survivorship_results.jsonl"


def run_one(fid: str, expr: str, universe: str):
    cmd = [PY, str(ROOT / "scripts" / "_ws_run_factor.py"),
           "--mode", "prescreen", "--factor-id", fid, "--name", fid,
           "--expression", expr, "--workdir", WORKDIR,
           "--data-source", "akshare", "--universe", universe,
           "--start-date", "20180102", "--end-date", "20260905"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800,
                       encoding="utf-8", errors="replace")
    line = None
    for ln in (p.stdout or "").splitlines():
        if ln.startswith("##WS_RESULT##"):
            line = json.loads(ln[len("##WS_RESULT##"):].strip())
    if line is None:
        line = {"factor_id": fid, "error": (p.stderr or "")[-400:]}
    with out_fp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    m = line.get("metrics") or {}
    print(f"[done] {fid}: rankic={m.get('rankic')} icir={m.get('icir')} "
          f"plat_ann={m.get('plat_ann_ret')} sharpe={m.get('plat_sharpe')} "
          f"mdd={m.get('plat_max_dd')}", flush=True)


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    # argv[2] 可覆盖股票池(默认合并压力面板): "zz1000" = 同代码重跑基线池,
    # 用于把 F2 冲击成本效应与幸存者池效应逐一拆开(五开关纪律)
    universe = sys.argv[2] if len(sys.argv) > 2 else "zz1000_plus_delisted_2018"
    guard_min = 1150 if universe == "zz1000_plus_delisted_2018" else 900
    out_fp = Path(WORKDIR) / f"survivorship_results_{universe}.jsonl"
    sys.path.insert(0, str(ROOT))
    from certalpha.panel_loader import build_panel
    _cache = (_ca_path('CERTALPHA_WS_ROOT', r"\data\akshare_cache\zz1000")
              if universe == "zz1000"
              else _ca_path('CERTALPHA_WS_ROOT', r"\data\akshare_cache\zz1000_plus_delisted_2018"))
    _b = build_panel(_cache)
    if len(_b.codes) < guard_min:
        print(f"[GUARD] 面板仅 {len(_b.codes)} 只(<{guard_min}), 拒绝开跑", flush=True)
        sys.exit(2)
    print(f"[GUARD] 面板 {universe}: {len(_b.codes)} 只通过质检, 开跑", flush=True)
    for fid, expr in FACTORS.items():
        if only and only not in fid:
            continue
        if out_fp.exists():  # 断点续传
            done = {json.loads(l).get("factor_id") for l in out_fp.read_text(encoding="utf-8").splitlines()}
            if fid in done:
                print(f"[skip] {fid} 已完成", flush=True)
                continue
        try:
            run_one(fid, expr, universe)
        except Exception as e:  # noqa: BLE101
            print(f"[fail] {fid}: {e}", flush=True)
    print("SURVIVORSHIP_RERUN_ALL_DONE", flush=True)
