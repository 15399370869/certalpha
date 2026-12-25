# -*- coding: utf-8 -*-
"""pku_alpha_select — 北京复赛 RA 特征集的折内 Alpha 选择 (协议 v1.1 修正 A2)。

每折: 公式池(挖掘窗 ⊂ 该折训练窗) → 该折 train 段重算门槛/剪枝/AlphaScore → top20。
  门槛: |ic_mine|>=0.01 ∧ n_days_mine>=200 ∧ coverage_mine>=0.5   (y5 重算, 不用池内旧IC)
  剪枝: 族内 mine 段 corr>0.90 保 |IC| 先者
  评分: select 段 (train-only, EMB=5 purge: mine_end=select_start-5-1, select_end=train_end-5日)
  Score = 0.4*IC_sel*(sign一致否则0) + 0.3*excess_ann(y5,x252/5) + 0.3*(1-TO) + 0.2*clip(ICIR,-3,3)/3
  方向 d = sign(ic_mine);  top20 (深圳嵌套同精神)
输出: certalpha_runs/pku_ml/<exp>/alpha/fold{k}_selected.json
池:  fold1<-nested/fold1, fold2<-nested/fold2, fold3<-nested/fold3, fold4<-全局 factory
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from certalpha import pku_factor_runtime as tf  # noqa: E402
from certalpha.pku_selection import daily_top_sets  # noqa: E402  (深圳生产实现, 纯函数)
from certalpha import pku_data as tm  # noqa: E402
from certalpha.pku_run_binding import alpha_selection_binding  # noqa: E402
from certalpha.orchestrator import compile_expression  # noqa: E402
from certalpha.prescreen import daily_rank_ic  # noqa: E402

DATA = tm.DATA
RUNS = REPO / "certalpha_runs" / "pku_ml"
EMB = 5
N_TOP = 20
POOL = {1: DATA / "nested/fold1/factory/candidates.parquet",
        2: DATA / "nested/fold2/factory/candidates.parquet",
        3: DATA / "nested/fold3/factory/candidates.parquet",
        4: DATA / "factory/candidates.parquet"}
TRAIN_END = {1: "2019-12-31", 2: "2020-12-31", 3: "2021-12-31", 4: "2022-12-31"}
FINAL_VAL_START = tm.FINAL_VAL_START


def build_y5() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """y5=close(t+5)/close(t)-1, 行物理截断至 dev_end (修正 A3)。"""
    close_full = tm.load_panel("train", "close")
    lim_full = tm.load_panel("train", "flag_limit_up")
    close, y5 = tm.development_forward_returns(close_full, horizon=5)
    dev_end = close.index[-1]
    lim = lim_full.loc[:dev_end].copy()
    assert y5.index.max() == dev_end, "dev 物理截断失败"
    return close, lim, y5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="pku_oof_v1")
    ap.add_argument("--folds", default="1,2,3,4")
    args = ap.parse_args()
    folds = [int(x) for x in args.folds.split(",")]
    EXP = RUNS / args.exp
    existing = [EXP / "alpha" / f"fold{k}_selected.json" for k in folds
                if (EXP / "alpha" / f"fold{k}_selected.json").exists()]
    if existing:
        raise RuntimeError(f"选集已存在，拒绝覆盖；请使用新的实验目录: {existing}")
    (EXP / "alpha").mkdir(parents=True, exist_ok=True)
    (EXP / "logs").mkdir(exist_ok=True)
    log = (EXP / "logs" / "alpha_select.log").open("a", encoding="utf-8")

    def p(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    t_start = time.time()
    close, lim, y5 = build_y5()
    masks = tm.build_training_mask(close, y5, flag_limit_up=lim,
                                   universe_member=tm.load_panel("train", "universe_member").reindex_like(close),
                                   is_tradable=tm.load_panel("train", "is_tradable").reindex_like(close))
    valid = masks["eval_valid"]
    tradable = masks["tradable"]
    idx = y5.index
    panel = tf.build_multifield_panel("train", end=idx[-1])
    p(f"[select] panel built ({time.time() - t_start:.0f}s) T={len(idx)}")

    expr_cache: dict[str, pd.DataFrame] = {}

    def vals(expr: str) -> pd.DataFrame:
        if expr not in expr_cache:
            f = compile_expression(tf._Spec(expr), panel)(panel)
            if isinstance(f, pd.Series):
                f = f.to_frame()
            f = f.reindex(index=idx, columns=close.columns)
            expr_cache[expr] = f.where(
                np.isfinite(f.to_numpy(copy=False))).astype(np.float32)
        return expr_cache[expr]

    for k in folds:
        tk = time.time()
        pool_p = POOL[k]
        cand = tm.load_registered_parquet(pool_p)
        cand = cand[cand["expression"].notna()].copy()
        train_end = pd.Timestamp(TRAIN_END[k])
        tr_pos = np.flatnonzero(idx <= train_end)
        assert len(tr_pos) > 0, f"fold{k} 训练段空"
        v0 = int(tr_pos[-1]) + 1                     # val 首位置
        n_tr = len(tr_pos)
        mine_end_i = int(0.6 * n_tr) - 1             # mine = 前60%, select = 后40%
        sel_start_i = mine_end_i + 1
        mine_eval = tr_pos[: mine_end_i + 1 - EMB + 1]        # <= mine_end-EMB+1-1... 见下断言
        # 语义对齐深圳 P0-1: mine_eval_end = select_start - EMB - 1 位置
        mine_eval_end = sel_start_i - EMB - 1
        mine_eval = tr_pos[: mine_eval_end + 1]
        sel_eval_end = tr_pos[-1] - EMB             # select 评估末位 = train_end位置-EMB (标签不入val)
        sel_eval = tr_pos[sel_start_i: sel_eval_end + 1]
        assert len(mine_eval) >= 200, f"fold{k} mine 评估段 {len(mine_eval)}<200"
        assert len(sel_eval) >= 50, f"fold{k} select 评估段 {len(sel_eval)}<50"
        s0, s1 = idx[mine_eval[0]], idx[mine_eval[-1]]
        q0, q1 = idx[sel_eval[0]], idx[sel_eval[-1]]
        in_mine = np.zeros(len(idx), dtype=bool); in_mine[mine_eval] = True
        in_sel = np.zeros(len(idx), dtype=bool); in_sel[sel_eval] = True
        y_mine = y5.where(valid.to_numpy() & in_mine[:, None])
        y_sel = y5.where(valid.to_numpy() & in_sel[:, None])
        mine_mask2d = (valid.to_numpy() & in_mine[:, None])
        p(f"[fold{k}] pool={pool_p.name}@{pool_p.parent.parent.name} n={len(cand)} "
          f"mine=[{s0.date()}..{s1.date()}]({len(mine_eval)}d) "
          f"sel=[{q0.date()}..{q1.date()}]({len(sel_eval)}d)")

        # --- 门槛: y5 重算 mine 段 IC/天数/覆盖 ---
        rows = []
        for r in cand.itertuples():
            v = vals(r.expression)
            ic = daily_rank_ic(v.where(mine_mask2d), y_mine, min_stocks=30)
            if len(ic) == 0:
                continue
            icm = float(ic.mean())
            n_days = int(len(ic))
            # coverage: mine 段 label_valid 位置上因子非 NaN 占比
            vm = v.to_numpy()[mine_mask2d]
            cov = float(np.isfinite(vm).mean()) if vm.size else 0.0
            if abs(icm) >= 0.01 and n_days >= 200 and cov >= 0.5:
                rows.append({"family": r.family, "expression": r.expression,
                             "ic_mine": round(icm, 4), "n_days_mine": n_days,
                             "coverage_mine": round(cov, 3),
                             "direction": int(np.sign(icm))})
        ok = pd.DataFrame(rows)
        if ok.empty:
            raise RuntimeError(f"fold{k} 门槛后无候选 (池 {pool_p})")
        ok = ok.sort_values("ic_mine", key=lambda s: s.abs(), ascending=False)
        p(f"[fold{k}] 门槛通过 {len(ok)}/{len(cand)}")

        # --- 族内剪枝 (mine 段 corr>0.90, 保 |IC| 先者) ---
        kept, pruned, fam_vals = [], [], {}
        for r in ok.itertuples():
            v = vals(r.expression)
            vn = v.to_numpy(copy=False)
            clash = None
            for kv in fam_vals.setdefault(r.family, []):
                a = kv[2]
                m = mine_mask2d & ~np.isnan(vn) & ~np.isnan(a)
                c = float(np.corrcoef(vn[m], a[m])[0, 1]) if int(m.sum()) > 1000 else 1.0
                if abs(c) > 0.90:
                    clash = (kv[1], round(abs(c), 3))
                    break
            if clash:
                pruned.append({"expression": r.expression, "family": r.family,
                               "vs": clash[0], "corr": clash[1]})
            else:
                kept.append(r.expression)
                fam_vals[r.family].append((None, r.expression, vn.astype(np.float32)))
        p(f"[fold{k}] 剪枝后 {len(kept)} (剪 {len(pruned)})")

        # --- select 段评分 ---
        scored = []
        keepr = ok[ok["expression"].isin(kept)]
        trad_sel = tradable.loc[q0:q1]
        y_sel_slice = y5.loc[q0:q1]
        for r in keepr.itertuples():
            d = r.direction
            v = vals(r.expression) * d
            ic = daily_rank_ic(v.where(in_sel[:, None] & valid.to_numpy()), y_sel, min_stocks=30)
            icm = float(ic.mean())
            icir = icm / max(float(ic.std()), 1e-9)
            # 超额 (y5 口径, 年化 x252/5): Top10% - 全体, 剔涨停
            seg = v.loc[q0:q1].where(trad_sel.to_numpy() & y_sel_slice.notna().to_numpy())
            seg = pd.DataFrame(seg, index=y_sel_slice.index, columns=y_sel_slice.columns)
            n_ok = seg.notna().sum(axis=1)
            rk = seg.rank(axis=1, ascending=False)
            top = rk.le((n_ok // 10).clip(lower=1), axis=0) & seg.notna()
            yy = y_sel_slice.where(seg.notna())
            day_ex = (yy.where(top).mean(axis=1) - yy.mean(axis=1))[n_ok >= 100]
            ex = float(day_ex.mean() * 252 / 5) if len(day_ex) else np.nan
            sets, _ = daily_top_sets(v.loc[q0:q1], trad_sel)
            to = [1 - len(a & b) / len(a | b) for a, b in zip(sets, sets[1:]) if a and b]
            toc = float(np.mean(to)) if to else np.nan
            scored.append({"family": r.family, "expression": r.expression,
                           "ic_mine": r.ic_mine, "ic_select": round(icm, 4),
                           "icir_select": round(icir, 2),
                           "excess_ann": round(ex, 4) if ex == ex else None,
                           "turnover": round(toc, 4) if toc == toc else None,
                           "coverage_mine": r.coverage_mine, "direction": d})
            if len(scored) % 20 == 0:
                p(f"[fold{k}] scoring {len(scored)}/{len(keepr)} "
                  f"({time.time() - tk:.0f}s)")
        sel = pd.DataFrame(scored)
        sel["sign_flip"] = np.sign(sel["ic_select"]) != np.sign(sel["ic_mine"])
        ic_signed = sel["ic_select"].where(~sel["sign_flip"], 0.0)
        sel["alpha_score"] = (0.4 * ic_signed
                              + 0.3 * sel["excess_ann"].astype(float)
                              + 0.3 * (1 - sel["turnover"].astype(float).fillna(0.5))
                              + 0.2 * (sel["icir_select"].clip(-3, 3) / 3))
        sel = sel.sort_values("alpha_score", ascending=False)
        top = sel.head(N_TOP)
        out = {
            "fold": k,
            "pool": str(pool_p.relative_to(DATA)).replace("\\", "/"),
            "pool_mining_bound": {1: "<=2019-10", 2: "<=2020-05",
                                  3: "<=2020-12", 4: "<=2022-03"}[k],
            "train_end": str(train_end.date()),
            "mine_eval": [str(s0.date()), str(s1.date())],
            "select_eval": [str(q0.date()), str(q1.date())],
            "EMB": EMB,
            "label": "y5 (先截断 dev 再计算 close(t+5)/close(t)-1；末5日缺失)",
            "label_protocol": "pku-ml-v1.2-development-boundary-4fold-y5",
            "data_manifest_sha256": tm.batch_data_manifest_hash(),
            "selection_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "selection_binding_sha256": alpha_selection_binding(REPO, data_hash=tm.batch_data_manifest_hash(), fold=k),
            "gates": "|ic_mine|>=0.01 ∧ n_days_mine>=200 ∧ coverage_mine>=0.5",
            "formula": "0.4*IC_sel*(sign一致否则0) + 0.3*excess_ann(y5,x252/5) + "
                       "0.3*(1-TO) + 0.2*clip(ICIR,-3,3)/3",
            "n_pool": int(len(cand)), "n_gates_pass": int(len(ok)),
            "n_after_prune": int(len(kept)), "n_sign_flip": int(sel["sign_flip"].sum()),
            "top": top.round(4).to_dict("records"),
            "family_counts": top["family"].value_counts().to_dict(),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(time.time() - tk),
        }
        fp = EXP / "alpha" / f"fold{k}_selected.json"
        fp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        expr_cache.clear()   # 跨折不累积 (4池并集可达 400 面板 -> OOM)
        p(f"[fold{k}] TOP{N_TOP} -> {fp.name} "
          f"(score {top['alpha_score'].min():.3f}..{top['alpha_score'].max():.3f}, "
          f"{time.time() - tk:.0f}s)")
    p(f"ALPHA_SELECT_DONE folds={folds} total={time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
