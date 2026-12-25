import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# O1 收尾: 真 ZZ1000 面板重跑四因子 + 平台口径复刻对账
# 串行执行(面板 pickle 已缓存, 每因子约 1-2 分钟)
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(_ca_repo(''))
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
WORKDIR = str(ROOT / "certalpha_runs" / "zz1000_rerun")
Path(WORKDIR).mkdir(parents=True, exist_ok=True)

FACTORS = {
    "E4_三合一复合_ZZ1000":
        "rank(-ts_mean((high-close)/(high-low+0.01),10) - ts_mean(corr(volume,close,10),10) - ts_std(close/ts_mean(close,20)-1,20))",
    "B2_背离平滑10_ZZ1000":
        "rank(-ts_mean(corr(volume,close,5),10))",
    "R20×背离复合_ZZ1000":
        "rank(-(close/delay(close,20)-1) - corr(volume,close,20))",
    # 复合跨风格 v3 去掉 rank(-total_mv): 同池等权下为常数, 横截面排序等价
    "复合跨风格_R24x池A_v3_ZZ1000":
        "rank(rank(ts_mean(rank(-corr(volume,close,20)),5)) + rank(ts_mean(rank(-corr(volume,close,20)),60)) + rank(rank(-ts_std(close/delay(close,1)-1,20))) + rank(ts_mean(rank(-ts_delta(close,5)/ts_std(close,5)),5)) + rank(rank((close/ts_mean(close,5)-close/ts_mean(close,20)) - (ts_std(volume,10)/ts_mean(volume,10)))) + rank(rank(-ema(corr(volume,close,3), 10))) + rank(rank(-ts_mean(corr(volume,close,3), 20))) + rank(rank(-ema(corr(volume,close,10), 10))) + rank(rank((close/ts_mean(close,5)-close/ts_mean(close,20)) - (ts_std(volume,5)/ts_mean(volume,5)))) + rank(rank(-ema(corr(amount,close,5), 10))) + rank(rank(-(ts_std(volume,20)/ts_mean(volume,20)))))",
}

out_fp = Path(WORKDIR) / "zz1000_rerun_results.jsonl"


def run_one(fid: str, expr: str):
    cmd = [PY, str(ROOT / "scripts" / "_ws_run_factor.py"),
           "--mode", "prescreen", "--factor-id", fid, "--name", fid,
           "--expression", expr, "--workdir", WORKDIR,
           "--data-source", "akshare", "--universe", "zz1000",
           "--start-date", "20150101", "--end-date", "20260905"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900,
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
          f"warn={bool(line.get('universe_warning'))}", flush=True)


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    # 守卫: 面板股票数 <900 说明 CSV 缓存还在拉取中, 拒绝用残缺面板出结果
    # (2026-09-06 实锤: 接力链误判拉取完成, 117 只残缺面板跑出了假指标)
    sys.path.insert(0, str(ROOT))
    from certalpha.panel_loader import build_panel
    _b = build_panel(_ca_path('CERTALPHA_WS_ROOT', r"\data\akshare_cache\zz1000"))
    if len(_b.codes) < 900:
        print(f"[GUARD] 面板仅 {len(_b.codes)} 只(<900), 缓存未拉完, 拒绝重跑", flush=True)
        sys.exit(2)
    print(f"[GUARD] 面板 {_b.meta.get('files_scanned', '?')} 文件 / {len(_b.codes)} 只通过质检, 开跑", flush=True)
    for fid, expr in FACTORS.items():
        if only and only not in fid:
            continue
        try:
            run_one(fid, expr)
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {fid}: {e}", flush=True)
    print("ZZ1000_RERUN_ALL_DONE", flush=True)
