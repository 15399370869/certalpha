import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""Kronos 正式跑批: 批量锚点 x 静态池 -> DL01-04 因子落盘 (真实权重, 无 Mock).

预注册: profiles/pku_certalpha/dl_protocol_v1.json (+ 修正案, 以修正案为准)
必做测试: --selftest 跑测试3 (截断面板共同锚点一致) + 测试4 (字段/日期范围登记)
用法:
  .venv/Scripts/python.exe scripts/pku_kronos_run.py --selftest
  .venv/Scripts/python.exe scripts/pku_kronos_run.py --run                 # 正式全量 (resume)
  .venv/Scripts/python.exe scripts/pku_kronos_run.py --run --anchors 2019-01-02,2019-01-09  # 试批
输出:
  certalpha_runs/pku_dl/kronos_run_v1/factors/anchor_YYYY-MM-DD.parquet (index=stock, DL01..DL04)
  certalpha_runs/pku_dl/kronos_run_v1/run_log.jsonl (逐锚点: 字段/日期范围/耗时/剔除票数)
  certalpha_runs/pku_dl/kronos_run_v1/factor_panel_{DL01..DL04}.parquet (收口装配, 日期x股票)
  certalpha_runs/pku_dl/kronos_run_v1/run_manifest.json (参数+SHA+计数)
"""
import argparse, hashlib, json, os, sys, time

os.environ.pop("PYTHONPATH", None)
os.environ.pop("PYTHONHOME", None)

KRONOS_SRC = os.environ.get("PKU_KRONOS_SRC", _ca_path('CERTALPHA_WS_ROOT', r"\kronos_src"))
WEIGHTS = os.environ.get("PKU_KRONOS_WEIGHTS", _ca_path('CERTALPHA_WS_ROOT', r"\kronos_weights"))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, KRONOS_SRC)

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosTokenizer, KronosPredictor
from certalpha import pku_data

POOL_PATH = os.path.join(ROOT, "profiles", "pku_certalpha", "dl_pool_top200.json")
PROTOCOL_PATH = os.path.join(ROOT, "profiles", "pku_certalpha", "dl_protocol_v1.json")
OUT_DIR = os.environ.get("PKU_KRONOS_OUT") or os.path.join(ROOT, "certalpha_runs", "pku_dl", "kronos_run_v1")
FACT_DIR = os.path.join(OUT_DIR, "factors")
LOG_PATH = os.path.join(OUT_DIR, "run_log.jsonl")
INPUT_FIELDS = ["open", "high", "low", "close", "volume", "amount"]
FACTOR_COLS = ["DL01", "DL02", "DL03", "DL04"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_panel(end_date):
    return pku_data.load_development_kline(end_date)


def make_predictor(threads):
    torch.set_num_threads(threads)
    tokenizer = KronosTokenizer.from_pretrained(os.path.join(WEIGHTS, "NeoQuasar--Kronos-Tokenizer-base"))
    model = Kronos.from_pretrained(os.path.join(WEIGHTS, "NeoQuasar--Kronos-small"))
    return KronosPredictor(model, tokenizer, device=None, max_context=512)


def build_windows(panel, pool, anchor, dates, lookback):
    """锚点 <= anchor 的等长窗 (等长是 predict_batch 硬约束). 前视防护: 只用 <=anchor 行."""
    df_list, x_ts_list, stocks, skipped = [], [], [], []
    for s in pool:
        df = pd.DataFrame({k: panel[k][s] for k in INPUT_FIELDS}).loc[:anchor].dropna().iloc[-lookback:]
        if len(df) == lookback:
            df_list.append(df[INPUT_FIELDS].reset_index(drop=True))
            x_ts_list.append(pd.Series(df.index))
            stocks.append(s)
        else:
            skipped.append(s)
    return df_list, x_ts_list, stocks, skipped


def predict_paths(predictor, df_list, x_ts_list, y_ts, seeds, pred_len=5, T=1.0, top_p=0.9):
    """逐 seed 独立采样 -> 每条路径的 pred_close[t+5]. API 内部对 paths 平均,
    离散度需外部实现 (协议 sample_count=4 => seeds 42..45 各一次 sample_count=1)."""
    outs = []
    for sd in seeds:
        torch.manual_seed(sd)
        outs.append(predictor.predict_batch(df_list, x_ts_list, [y_ts] * len(df_list),
                                            pred_len=pred_len, T=T, top_p=top_p,
                                            sample_count=1, verbose=False))
    # (n_seeds, n_series) 的 pred_close[t+5] (最后一个预测日)
    return np.array([[float(o["close"].iloc[-1]) for o in row] for row in outs])


def factors_from_paths(paths, anchor_close):
    r5 = paths / anchor_close[None, :] - 1.0          # (n_seeds, n_series)
    dl01 = r5.mean(axis=0)
    dl02 = r5.std(axis=0, ddof=0)
    dl03 = (r5 > 0).mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dl04 = np.where(dl02 > 0, dl01 / dl02, np.nan)
    return np.vstack([dl01, dl02, dl03, dl04]).T


def append_log(rec):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_batch(args):
    os.makedirs(FACT_DIR, exist_ok=True)
    params = {"lookback": args.lookback, "step": args.step, "pred_len": args.pred_len,
              "seeds": args.seed_list, "end": args.end,
              "T": args.temperature, "top_p": args.top_p}
    fp = os.path.join(OUT_DIR, "params.json")
    if os.path.exists(fp):
        old = json.load(open(fp, encoding="utf-8"))
        if old != params and not args.force:
            print(f"[kronos_run] FATAL 参数指纹不匹配 (resume 禁混参数):\n  old={old}\n  new={params}\n"
                  f"  换参数须新开输出目录或 --force", flush=True)
            sys.exit(2)
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)
    pool_meta = json.load(open(POOL_PATH, encoding="utf-8"))
    pool = pool_meta["stocks"]
    panel, dates = load_panel(args.end)
    last_ok = len(dates) - (args.pred_len + 1)
    if args.anchors:
        anchor_list = [pd.Timestamp(a) for a in args.anchors.split(",")]
        anchor_list = [a for a in anchor_list if a <= dates[min(last_ok, len(dates) - 1)]]
    else:
        anchor_list = list(dates[args.lookback: last_ok + 1: args.step])
    todo = [a for a in anchor_list
            if not os.path.exists(os.path.join(FACT_DIR, f"anchor_{a.date()}.parquet"))]
    print(f"[kronos_run] anchors_total={len(anchor_list)} todo={len(todo)} "
          f"pool={len(pool)} lookback={args.lookback} step={args.step} "
          f"seeds={args.seeds} end={args.end}", flush=True)
    print(f"[kronos_run] input_fields={INPUT_FIELDS} panel={dates[0].date()}..{dates[-1].date()} "
          f"(切至 {args.end})", flush=True)  # 必做测试4: 字段/日期范围登记
    if not todo:
        print("[kronos_run] nothing to do", flush=True)
    predictor = make_predictor(args.threads)
    t_all = time.time()
    for k, anchor in enumerate(todo, 1):
        t0 = time.time()
        df_list, x_ts_list, stocks, skipped = build_windows(panel, pool, anchor, dates, args.lookback)
        if len(df_list) < 20:
            append_log({"anchor": str(anchor.date()), "n_series": len(df_list),
                        "status": "skip_too_few", "skipped": len(skipped)})
            print(f"[kronos_run] {k}/{len(todo)} {anchor.date()} n={len(df_list)} SKIP(too few)", flush=True)
            continue
        pos = int(dates.searchsorted(anchor))
        y_ts = pd.Series(dates[pos + 1: pos + 1 + args.pred_len])
        if len(y_ts) < args.pred_len:
            append_log({"anchor": str(anchor.date()), "status": "skip_short_y"})
            continue
        paths = predict_paths(predictor, df_list, x_ts_list, y_ts,
                              seeds=args.seed_list, pred_len=args.pred_len,
                              T=args.temperature, top_p=args.top_p)
        anchor_close = np.array([float(df["close"].iloc[-1]) for df in df_list])
        fac = factors_from_paths(paths, anchor_close)
        out = pd.DataFrame(fac, index=stocks, columns=FACTOR_COLS)
        out.index.name = "stock"
        out["pred_close_t5"] = paths.mean(axis=0)
        out["anchor_close"] = anchor_close
        out["y_start"], out["y_end"] = str(y_ts.iloc[0].date()), str(y_ts.iloc[-1].date())
        out.to_parquet(os.path.join(FACT_DIR, f"anchor_{anchor.date()}.parquet"))
        dt = time.time() - t0
        rec = {"anchor": str(anchor.date()), "n_series": len(stocks), "n_skipped": len(skipped),
               "x_first": str(x_ts_list[0].iloc[0].date()), "x_last": str(anchor.date()),
               "y_start": str(y_ts.iloc[0].date()), "y_end": str(y_ts.iloc[-1].date()),
               "input_fields": INPUT_FIELDS, "seeds": args.seed_list,
               "lookback": args.lookback, "elapsed_s": round(dt, 1), "status": "ok"}
        append_log(rec)
        print(f"[kronos_run] {k}/{len(todo)} {anchor.date()} n={len(stocks)} "
              f"drop={len(skipped)} {dt:.0f}s", flush=True)
    # 收口: 装配宽面板
    files = sorted(os.listdir(FACT_DIR))
    if files:
        frames, keep = {}, []
        for fn in files:
            if not fn.startswith("anchor_"):
                continue
            d = pd.read_parquet(os.path.join(FACT_DIR, fn))
            dt_idx = pd.Timestamp(fn[len("anchor_"):-len(".parquet")])
            frames[dt_idx] = d[FACTOR_COLS]
            keep.append(dt_idx)
        # 装配: 每因子 日期 x 股票
        for c in FACTOR_COLS:
            rows = []
            for a in sorted(frames):
                s = frames[a][c].copy()
                s.index = pd.MultiIndex.from_product([[a], s.index], names=["date", "stock"])
                rows.append(s)
            panel_c = pd.concat(rows).unstack("stock").sort_index()
            panel_c.to_parquet(os.path.join(OUT_DIR, f"factor_panel_{c}.parquet"))
    manifest = {
        "params": {"lookback": args.lookback, "step": args.step, "pred_len": args.pred_len,
                   "seeds": args.seed_list, "T": args.temperature, "top_p": args.top_p,
                   "end": args.end, "threads": args.threads, "pool_n": len(pool)},
        "pool_sha256": sha256_file(POOL_PATH),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "anchors_done": len([f for f in files if f.startswith("anchor_")]),
        "wall_s": round(time.time() - t_all, 1),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch": torch.__version__, "device": str(getattr(predictor, "device", "cpu")),
    }
    with open(os.path.join(OUT_DIR, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[kronos_run] DONE anchors_done={manifest['anchors_done']} "
          f"wall={manifest['wall_s']}s -> {OUT_DIR}", flush=True)


def selftest(args):
    """必做测试3: 截断面板共同锚点一致. 从完整面板与"截断于锚点前 T1/T2"的面板分别构建
    同一锚点窗口与预测, 必须 allclose (证明跑批输入不依赖锚点之后的数据)."""
    pool_meta = json.load(open(POOL_PATH, encoding="utf-8"))
    pool = pool_meta["stocks"][:5]
    panel, dates = load_panel(args.end)
    anchor = dates[args.lookback + 40]
    y_pos = int(dates.searchsorted(anchor))
    y_ts = pd.Series(dates[y_pos + 1: y_pos + 1 + args.pred_len])
    predictor = make_predictor(args.threads)

    def pred_at(pan):
        df_list, x_ts_list, _, _ = build_windows(pan, pool, anchor, dates, args.lookback)
        return predict_paths(predictor, df_list, x_ts_list, y_ts,
                             seeds=[42], pred_len=args.pred_len,
                             T=args.temperature, top_p=args.top_p)

    full = pred_at(panel)
    # 截断1: 只留到锚点; 截断2: 留到锚点后 30 个交易日 (晚于锚点的数据不得影响锚点窗)
    cut1 = {k: v.loc[:anchor] for k, v in panel.items()}
    cut2 = {k: v.loc[: dates[min(y_pos + 30, len(dates) - 1)]] for k, v in panel.items()}
    p1, p2 = pred_at(cut1), pred_at(cut2)
    same1 = np.allclose(full, p1, rtol=0, atol=0, equal_nan=True)
    same2 = np.allclose(full, p2, rtol=0, atol=0, equal_nan=True)
    print(f"[selftest3] anchor={anchor.date()} n={len(full[0])} "
          f"trunc@anchor identical={same1} trunc@anchor+30 identical={same2}", flush=True)
    assert same1 and same2, "测试3失败: 截断面板共同锚点预测不一致"
    print("[selftest3] PASS (截断面板共同锚点一致)", flush=True)
    print(f"[selftest4] input_fields={INPUT_FIELDS} y_range={y_ts.iloc[0].date()}..{y_ts.iloc[-1].date()} "
          f"panel={dates[0].date()}..{dates[-1].date()} (registered in run_log.jsonl)", flush=True)
    print("[selftest] ALL PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--force", action="store_true", help="参数变更时强制覆盖指纹")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--anchors", default="", help="逗号分隔锚点日 (试批)")
    ap.add_argument("--lookback", type=int, default=256)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--pred-len", type=int, default=5)
    ap.add_argument("--seeds", default="42,43,44,45")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--end", default="2023-08-07", help="锚点上界 (OOF 尾, holdout 不触)")
    args = ap.parse_args()
    args.seed_list = [int(s) for s in args.seeds.split(",")]
    if args.selftest:
        selftest(args)
    elif args.run:
        run_batch(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
