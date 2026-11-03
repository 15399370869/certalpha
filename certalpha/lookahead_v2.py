# -*- coding: utf-8 -*-
"""lookahead_v2 — 审计修复轮黑盒前视探针 (2026-09-17, 用户 P0-2 逐条落地)。

对 lookahead.py v1 四类可复现漏检的封堵:
  2.1 容差:   eps_tol = max(1e-12, 64·eps·scale), 不再是 1%×q75 业务量级。
  2.2 覆盖:   合成面板 **全日期前缀** 截断穷举 (缩小股票数, 成本可控);
              真实面板另做分层探针 (边界/尾部/年度/停牌恢复/涨跌停/缺失突变)。
  2.3 状态:   **干净子进程三方隔离**: f_full / f_cut(逐前缀) / f_perturb 各在全新
              python 进程中计算, 清除继承的内存状态;
              扰动测试: 改写 cut 之后数据, 要求 cut 及以前输出逐元素不变。
  2.4 非有限: _compare_row 分类矩阵 (NaN/±inf/inf−inf/符号翻转), 一侧有限另一侧非有限即违规。
  f_full 绑定: 受限 DSL 在全新子进程重算，报告绑定完整 expression_hash + panel_hash，
               不接受调用方预置因子结果。

fail-closed: 任何异常 (编译/子进程/形状/对齐/非有限/扰动) → verdict=rejected。

对外接口:
  certify_isolated(expression, ...) -> report dict              (工厂主链, 仅受限 DSL)
  certify_isolated_test_only(func_ref, ...) -> report dict       (测试反例, 不具生产认证资格)
  certify(fn, expression, ...) -> report dict                   (内存态快速反例自测用)

安全边界: 子进程只能隔离继承的进程内状态, 不能阻止任意 Python 函数重新读取外部
全样本。因此生产入口不接受 func_ref，只编译 Restricted DSL，数据仅来自显式 panel。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from certalpha.lookahead import _compare_row, eps_tol

REPO = Path(__file__).resolve().parent.parent

_HASH_CHUNK_BYTES = 1 << 20


def _sha256(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
    return h.hexdigest()


def _update_blob(h: "hashlib._Hash", label: str, blob: bytes | memoryview) -> None:
    """Length-frame and stream one hash component (prevents concatenation ambiguity)."""
    tag = label.encode("utf-8")
    h.update(len(tag).to_bytes(4, "little")); h.update(tag)
    view = memoryview(blob).cast("B")
    h.update(len(view).to_bytes(8, "little"))
    for start in range(0, len(view), _HASH_CHUNK_BYTES):
        h.update(view[start:start + _HASH_CHUNK_BYTES])


def _label_token(value):
    """JSON-safe, type-preserving token for index/column labels."""
    if value is pd.NA or value is pd.NaT:
        return {"t": "missing", "v": None}
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        return {"t": "none", "v": None}
    if isinstance(value, bool):
        return {"t": "bool", "v": value}
    if isinstance(value, int):
        return {"t": "int", "v": str(value)}
    if isinstance(value, float):
        if np.isnan(value):
            return {"t": "float", "v": "nan"}
        if np.isposinf(value):
            return {"t": "float", "v": "+inf"}
        if np.isneginf(value):
            return {"t": "float", "v": "-inf"}
        return {"t": "float", "v": value.hex()}
    if isinstance(value, str):
        return {"t": "str", "v": value}
    if isinstance(value, pd.Timestamp):
        return {"t": "timestamp", "v": value.isoformat()}
    raise TypeError(f"unsupported axis label type: {type(value).__name__}")


def _label_from_token(token):
    kind, value = token["t"], token["v"]
    if kind == "none":
        return None
    if kind == "missing":
        return pd.NA
    if kind == "bool":
        return bool(value)
    if kind == "int":
        return int(value)
    if kind == "float":
        if value == "nan":
            return float("nan")
        if value == "+inf":
            return float("inf")
        if value == "-inf":
            return float("-inf")
        return float.fromhex(value)
    if kind == "str":
        return str(value)
    if kind == "timestamp":
        return pd.Timestamp(value)
    raise ValueError(f"unknown axis label token: {kind}")


def _columns_json(columns: pd.Index) -> str:
    if isinstance(columns, pd.MultiIndex):
        labels = [[_label_token(x) for x in tup] for tup in columns.tolist()]
        names = [_label_token(x) for x in columns.names]
        payload = {"multi": True, "names": names, "labels": labels}
    else:
        payload = {"multi": False, "names": [_label_token(columns.name)],
                   "labels": [_label_token(x) for x in columns.tolist()]}
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _columns_from_json(payload: str) -> pd.Index:
    obj = json.loads(payload)
    names = [_label_from_token(x) for x in obj["names"]]
    if obj["multi"]:
        labels = [tuple(_label_from_token(x) for x in row) for row in obj["labels"]]
        return pd.MultiIndex.from_tuples(labels, names=names)
    return pd.Index([_label_from_token(x) for x in obj["labels"]], name=names[0])


def _expected_factor_columns(panel: pd.DataFrame) -> pd.Index:
    """Factor contract: one output column per stock, in the panel's code order."""
    if isinstance(panel.columns, pd.MultiIndex):
        level = "code" if "code" in panel.columns.names else panel.columns.nlevels - 1
        return panel.columns.get_level_values(level).drop_duplicates()
    return panel.columns.copy()


def _validate_panel(panel: pd.DataFrame, where: str) -> None:
    if not isinstance(panel, pd.DataFrame):
        raise TypeError(f"{where}: panel must be DataFrame")
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError(f"{where}: panel index must be DatetimeIndex")
    if panel.index.has_duplicates or not panel.index.is_monotonic_increasing:
        raise ValueError(f"{where}: panel index must be unique and increasing")
    if panel.columns.has_duplicates:
        raise ValueError(f"{where}: panel columns contain duplicates")
    if len(panel) == 0 or panel.shape[1] == 0:
        raise ValueError(f"{where}: panel must be non-empty")


def _validate_factor_output(factor, panel: pd.DataFrame, where: str) -> pd.DataFrame:
    """Strict date/stock contract; warm-up must be NaN, never dropped rows/columns."""
    if not isinstance(factor, pd.DataFrame):
        raise TypeError(f"{where}: factor_fn must return DataFrame")
    if factor.index.has_duplicates or factor.columns.has_duplicates:
        raise ValueError(f"{where}: duplicate factor index/columns")
    expected_cols = _expected_factor_columns(panel)
    if not factor.index.equals(panel.index) or factor.index.names != panel.index.names:
        raise ValueError(f"{where}: factor index differs from input panel index")
    if not factor.columns.equals(expected_cols) or factor.columns.names != expected_cols.names:
        raise ValueError(f"{where}: factor columns differ from input stock universe/order")
    # Conversion is also part of the contract: object/string factors are invalid.
    factor.to_numpy(np.float64)
    return factor


def panel_hash(panel: pd.DataFrame) -> str:
    """Full, framed SHA-256 over schema, complete axes and every value byte."""
    _validate_panel(panel, "panel_hash")
    h = hashlib.sha256()
    _update_blob(h, "version", b"certalpha-panel-v2")
    _update_blob(h, "shape", json.dumps(list(panel.shape)).encode("ascii"))
    _update_blob(h, "index_class", type(panel.index).__name__.encode("utf-8"))
    _update_blob(h, "index_names", json.dumps(
        [_label_token(x) for x in panel.index.names], sort_keys=True).encode("utf-8"))
    _update_blob(h, "index_timezone", str(panel.index.tz or "").encode("utf-8"))
    idx = np.ascontiguousarray(panel.index.asi8.astype("<i8", copy=False))
    _update_blob(h, "index_ns", idx)
    _update_blob(h, "columns", _columns_json(panel.columns).encode("utf-8"))
    _update_blob(h, "column_dtypes", json.dumps(
        [str(x) for x in panel.dtypes], ensure_ascii=False,
        separators=(",", ":")).encode("utf-8"))

    values = panel.to_numpy(copy=False)
    _update_blob(h, "values_common_dtype", str(values.dtype).encode("ascii", errors="backslashreplace"))
    if values.dtype.hasobject:
        # Object panels are not used by retired_source, but hash them without lossy str coercion.
        for start in range(0, len(panel), 256):
            tokens = [[_label_token(x) for x in row] for row in values[start:start + 256].tolist()]
            _update_blob(h, f"values_object_{start}", json.dumps(
                tokens, ensure_ascii=False, sort_keys=True,
                separators=(",", ":")).encode("utf-8"))
    else:
        target_dtype = values.dtype.newbyteorder("<")
        rows_per_chunk = max(1, _HASH_CHUNK_BYTES // max(values.shape[1] * values.dtype.itemsize, 1))
        for start in range(0, len(panel), rows_per_chunk):
            block = np.ascontiguousarray(values[start:start + rows_per_chunk], dtype=target_dtype)
            if block.dtype.kind in "fc" and np.isnan(block).any():
                block = block.copy()
                block[np.isnan(block)] = np.nan  # canonical NaN payload
            _update_blob(h, f"values_{start}", block)
    return h.hexdigest()


def _save_panel_npz(path: Path, panel: pd.DataFrame) -> None:
    _validate_panel(panel, str(path))
    np.savez_compressed(
        path,
        values=panel.to_numpy(np.float64),
        index_ns=np.ascontiguousarray(panel.index.asi8.astype("<i8", copy=False)),
        index_tz=np.asarray(str(panel.index.tz or "")),
        index_name_json=np.asarray(json.dumps(_label_token(panel.index.name), ensure_ascii=False)),
        columns_json=np.asarray(_columns_json(panel.columns)),
    )


def _load_panel_npz(path: str) -> pd.DataFrame:
    with np.load(path, allow_pickle=False) as z:
        values = z["values"]
        ns = z["index_ns"].astype(np.int64, copy=False)
        tz = str(z["index_tz"].item())
        name = _label_from_token(json.loads(str(z["index_name_json"].item())))
        columns = _columns_from_json(str(z["columns_json"].item()))
    if tz:
        idx = pd.DatetimeIndex(pd.to_datetime(ns, utc=True).tz_convert(tz), name=name)
    else:
        idx = pd.DatetimeIndex(ns, name=name)
    panel = pd.DataFrame(values, index=idx, columns=columns)
    _validate_panel(panel, "worker input")
    return panel


def _output_metadata(factor: pd.DataFrame) -> dict:
    return {
        "index_ns": np.ascontiguousarray(factor.index.asi8.astype("<i8", copy=False)),
        "columns_json": np.asarray(_columns_json(factor.columns)),
    }


def make_synthetic_panel(n_days: int = 200, n_stocks: int = 40, seed: int = 20260917
                         ) -> pd.DataFrame:
    """确定性合成 OHLCV 面板 (MultiIndex field×code), 注入 pre-listing NaN、
    停牌段+恢复日、连续涨停、缺失模式突变、尾部边界。与真实数据无关 →
    无未来缓存可言, 探针在此做全日期前缀穷举。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=n_days)
    cols = [f"S{i:04d}" for i in range(n_stocks)]
    steps = rng.normal(0, 0.02, (n_days, n_stocks))
    close = 10.0 * np.exp(np.cumsum(steps * 0.3, axis=0))
    start = rng.integers(0, n_days // 3, n_stocks)          # pre-listing 前导 NaN
    for j in range(n_stocks):
        close[:start[j], j] = np.nan
    for j in range(0, n_stocks, 5):                          # 停牌段 + 恢复
        s = int(rng.integers(n_days // 2, n_days - max(15, n_days // 8)))
        L = int(rng.integers(3, max(4, n_days // 15)))
        close[s:s + L, j] = np.nan
    for j in range(2, n_stocks, 9):                          # 连续涨停 +10%
        lo, hi = max(20, n_days // 4), n_days - max(30, n_days // 6)
        if hi > lo:
            s = int(rng.integers(lo, hi))
            for k in range(3):
                if s + k < n_days and np.isfinite(close[s + k - 1, j]):
                    close[s + k, j] = close[s + k - 1, j] * 1.10
    close = pd.DataFrame(close, index=dates, columns=cols)
    high = close * (1 + np.abs(rng.normal(0, 0.01, close.shape)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, close.shape)))
    open_ = close.shift(1).combine_first(close)   # open(t)=close(t-1), 首日=open=close; 无未来
    vol = pd.DataFrame(np.abs(rng.normal(1e6, 3e5, close.shape)) + 1.0, index=dates, columns=cols)
    amount = vol * close
    blocks = {"close": close, "high": high, "low": low, "open": open_,
              "volume": vol, "amount": amount}
    mi = pd.MultiIndex.from_product([list(blocks), cols], names=["field", "code"])
    return pd.DataFrame(np.concatenate([b.to_numpy() for b in blocks.values()], axis=1),
                        index=dates, columns=mi)


# ────────────────────────── 子进程 worker ──────────────────────────
# 用法: python -m certalpha.lookahead_v2 <job.json>
# job = {mode, expr, panel_npz, out_npz, probes?, noise_seed?}
# mode: full | cuts | perturb

def worker_main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    mode, expr = job["mode"], job.get("expr", "")
    panel = _load_panel_npz(job["panel_npz"])
    idx = panel.index
    sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
    if job.get("func_ref"):
        # 测试专用: 从可导入模块加载任意 factor_fn (验证隔离性对缓存型因子的效果)
        import importlib
        mod_name, fname = job["func_ref"].rsplit(".", 1)
        fn = getattr(importlib.import_module(mod_name), fname)
    else:
        from certalpha.orchestrator import compile_expression

        class _Spec:
            expression = expr

        fn = compile_expression(_Spec(), panel)
    out = {}
    if mode == "full":
        f = _validate_factor_output(fn(panel), panel, "full")
        out = {"values": f.to_numpy(np.float64),
               **_output_metadata(f)}
    elif mode == "cuts":
        # ⚠ 不在本进程先跑全样本 (否则缓存型因子把未来统计缓存进模块级, 截断调用
        #   读到同一污染缓存, 两路盲区和而为一)。本进程只做前缀计算。
        rows = []
        for d in job["probes"]:
            d = int(d)
            if d < 0 or d >= len(panel):
                raise IndexError(f"cuts: probe position out of range: {d}")
            date_d = idx[d]
            cut_panel = panel.loc[:date_d]
            fc = _validate_factor_output(fn(cut_panel), cut_panel, f"cuts[{d}]")
            rows.append(fc.iloc[-1].to_numpy(np.float64))
        out = {"values": np.stack(rows),
               "probe_pos": np.asarray(job["probes"], dtype=np.int64),
               "probe_index_ns": idx[np.asarray(job["probes"], dtype=np.int64)].asi8,
               "columns_json": np.asarray(_columns_json(_expected_factor_columns(panel)))}
    elif mode == "perturb":
        rows = []
        arr0 = panel.to_numpy(np.float64)
        for d in job["probes"]:
            d = int(d)
            if d < 0 or d >= len(panel):
                raise IndexError(f"perturb: probe position out of range: {d}")
            rng = np.random.default_rng(int(job["noise_seed"]) * 100_003 + d)
            arr = arr0.copy()
            tail = np.flatnonzero(np.asarray(idx > idx[d]))
            finite = np.isfinite(arr[tail])
            noise = rng.normal(0, 1.0, arr[tail].shape)
            arr[tail] = np.where(finite, arr[tail] + noise, arr[tail])
            pp = pd.DataFrame(arr, index=idx, columns=panel.columns)
            fp = _validate_factor_output(fn(pp), pp, f"perturb[{d}]")
            rows.append(fp.iloc[d].to_numpy(np.float64))
        out = {"values": np.stack(rows),
               "probe_pos": np.asarray(job["probes"], dtype=np.int64),
               "probe_index_ns": idx[np.asarray(job["probes"], dtype=np.int64)].asi8,
               "columns_json": np.asarray(_columns_json(_expected_factor_columns(panel)))}
    else:
        raise ValueError(f"unknown worker mode: {mode}")
    np.savez_compressed(job["out_npz"], **out)
    return 0


def _spawn(job: dict, tmp: Path, timeout_s: float = 900) -> dict:
    job_token = _sha256(json.dumps(job, ensure_ascii=False, sort_keys=True))[:16]
    jp = tmp / f"job_{job['mode']}_{job_token}.json"
    op = tmp / f"{job['mode']}_{jp.stem}.npz"
    job = dict(job, out_npz=str(op))
    jp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    pp = job.get("py_path")
    if pp:
        env["PYTHONPATH"] = pp + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-m", "certalpha.lookahead_v2", str(jp)],
                       cwd=str(REPO), capture_output=True, encoding="utf-8", errors="replace",
                       timeout=timeout_s, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"probe worker {job['mode']} exit={r.returncode}: {r.stderr[-400:]}")
    with np.load(op, allow_pickle=False) as result:
        return {key: result[key] for key in result.files}


def _validate_probe_positions(probes, panel: pd.DataFrame, where: str) -> list[int]:
    out = [int(x) for x in probes]
    if not out:
        raise ValueError(f"{where}: no probe positions")
    if len(set(out)) != len(out):
        raise ValueError(f"{where}: duplicate probe positions")
    if min(out) < 0 or max(out) >= len(panel):
        raise IndexError(f"{where}: probe position out of range")
    return out


def _npz_text(value) -> str:
    return str(np.asarray(value).item())


def _validate_worker_full(pack: dict, panel: pd.DataFrame, where: str) -> np.ndarray:
    required = {"values", "index_ns", "columns_json"}
    if not required <= set(pack):
        raise ValueError(f"{where}: worker output missing keys {sorted(required - set(pack))}")
    values = np.asarray(pack["values"])
    expected_shape = (len(panel), len(_expected_factor_columns(panel)))
    if values.shape != expected_shape:
        raise ValueError(f"{where}: worker values shape {values.shape} != {expected_shape}")
    if not np.array_equal(np.asarray(pack["index_ns"], dtype=np.int64), panel.index.asi8):
        raise ValueError(f"{where}: worker index metadata mismatch")
    if _npz_text(pack["columns_json"]) != _columns_json(_expected_factor_columns(panel)):
        raise ValueError(f"{where}: worker columns metadata mismatch")
    return values


def _validate_worker_probes(pack: dict, panel: pd.DataFrame, probes: list[int],
                            where: str) -> np.ndarray:
    required = {"values", "probe_pos", "probe_index_ns", "columns_json"}
    if not required <= set(pack):
        raise ValueError(f"{where}: worker output missing keys {sorted(required - set(pack))}")
    expected_pos = np.asarray(probes, dtype=np.int64)
    got_pos = np.asarray(pack["probe_pos"], dtype=np.int64)
    if not np.array_equal(got_pos, expected_pos):
        raise ValueError(f"{where}: requested/matched probe positions differ")
    if not np.array_equal(np.asarray(pack["probe_index_ns"], dtype=np.int64),
                          panel.index[expected_pos].asi8):
        raise ValueError(f"{where}: probe date metadata mismatch")
    expected_shape = (len(probes), len(_expected_factor_columns(panel)))
    values = np.asarray(pack["values"])
    if values.shape != expected_shape:
        raise ValueError(f"{where}: worker values shape {values.shape} != {expected_shape}")
    if _npz_text(pack["columns_json"]) != _columns_json(_expected_factor_columns(panel)):
        raise ValueError(f"{where}: worker columns metadata mismatch")
    return values


# ────────────────────────── 主认证接口 ──────────────────────────

def _certify_isolated_impl(expression: str, synth_panel: Optional[pd.DataFrame] = None,
                           real_panel: Optional[pd.DataFrame] = None,
                           real_probe_dates: Optional[list[int]] = None,
                           tmp_dir: Optional[str] = None,
                           func_ref: Optional[str] = None) -> dict:
    """Shared subprocess engine. Arbitrary func_ref is reachable only via test-only API."""
    eh = _sha256("expr", expression)
    EXTRA = {"func_ref": func_ref} if func_ref else {}
    rep = {"expression": expression, "expression_hash": eh,
           "lookahead_checked": True, "probe_subprocess": True,
           "certification_scope": "test_only" if func_ref else "restricted_dsl_panel_only",
           "production_eligible": not bool(func_ref),
           "tolerance_policy": "eps(64·eps·scale)", "verdict": "certified",
           "lookahead": False, "violation_count": 0, "worst_diff": 0.0,
           "violations": []}
    if tmp_dir is not None:
        base_tmp = Path(tmp_dir)
        base_tmp.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="la_v2_", dir=str(base_tmp)))
    else:
        tmp = Path(tempfile.mkdtemp(prefix="la_v2_"))
    try:
        P = synth_panel if synth_panel is not None else make_synthetic_panel()
        ph = panel_hash(P)
        rep.update({"synth_panel_hash": ph, "synth_days": int(len(P))})
        _save_panel_npz(tmp / "synth.npz", P)
        all_probes = _validate_probe_positions(range(len(P)), P, "synthetic")
        base = _spawn({"mode": "full", "expr": expression, "panel_npz": str(tmp / "synth.npz"), **EXTRA}, tmp)
        fv = _validate_worker_full(base, P, "synthetic full")
        cuts = _spawn({"mode": "cuts", "expr": expression, "panel_npz": str(tmp / "synth.npz"),
                       "probes": all_probes, **EXTRA}, tmp, timeout_s=2400)
        per = _spawn({"mode": "perturb", "expr": expression, "panel_npz": str(tmp / "synth.npz"),
                      "probes": all_probes, "noise_seed": 20260917, **EXTRA}, tmp, timeout_s=2400)
        cut_values = _validate_worker_probes(cuts, P, all_probes, "synthetic cuts")
        per_values = _validate_worker_probes(per, P, all_probes, "synthetic perturb")
        rep["probe_dates"] = {"n_prefix": len(all_probes),
                              "n_perturb": len(all_probes), "all_dates": True}
        rep["synth_probe_stats"] = {"requested": len(all_probes),
                                    "matched": len(all_probes),
                                    "compared_prefix": 0,
                                    "compared_perturb": 0,
                                    "skipped": 0}
        viol = []
        # 非有限输出政策: 因子输出含 ±inf → 独立拒绝类 (NaN 为合法缺失, 不在此列);
        # 全面板无一有限值 → 退化零信号, 同样 fail-closed (审计令 09-17)
        infmask = np.isinf(fv)
        if infmask.any():
            viol.append({"kind": "output_inf", "pos": -1,
                         "n_inf": int(infmask.sum())})
        if not np.isfinite(fv).any():
            viol.append({"kind": "output_all_nonfinite", "pos": -1,
                         "shape": list(fv.shape)})
        for values, kind, stat_key in ((cut_values, "truncation", "compared_prefix"),
                                       (per_values, "future_perturb", "compared_perturb")):
            for k, d in enumerate(all_probes):
                date_d = str(P.index[d])
                a = fv[d]
                b = values[k]
                tol = eps_tol(a, b)
                v = _compare_row(a, b, tol)
                rep["synth_probe_stats"][stat_key] += 1
                if v:
                    viol.append({"kind": kind, "pos": int(d), "date": date_d,
                                 "tol": tol, **v})
        # 真实面板分层探针 (可选)
        if real_panel is not None:
            if real_probe_dates is None:
                raise ValueError("real_panel supplied without real_probe_dates")
            real_probes = _validate_probe_positions(real_probe_dates, real_panel, "real")
            rph = panel_hash(real_panel)
            rep.update({"real_panel_hash": rph, "real_days": int(len(real_panel)),
                        "real_probe_dates": [str(pd.Timestamp(real_panel.index[int(d)]).date())
                                              for d in real_probes]})
            _save_panel_npz(tmp / "real.npz", real_panel)
            rbase = _spawn({"mode": "full", "expr": expression,
                            "panel_npz": str(tmp / "real.npz"), **EXTRA},
                           tmp, timeout_s=1800)
            rfv = _validate_worker_full(rbase, real_panel, "real full")
            rcuts = _spawn({"mode": "cuts", "expr": expression, "panel_npz": str(tmp / "real.npz"),
                            "probes": real_probes, **EXTRA}, tmp, timeout_s=3600)
            rcut_values = _validate_worker_probes(rcuts, real_panel, real_probes, "real cuts")
            rep["real_prefix_points"] = len(real_probes)  # legacy report field
            rep["real_probe_stats"] = {"requested": len(real_probes),
                                       "matched": len(real_probes),
                                       "compared": 0, "skipped": 0}
            for k, d in enumerate(real_probes):
                date_d = str(real_panel.index[d])
                a, b = rfv[d], rcut_values[k]
                v = _compare_row(a, b, eps_tol(a, b))
                rep["real_probe_stats"]["compared"] += 1
                if v:
                    viol.append({"kind": "truncation_real", "pos": int(d), "date": date_d, **v})
            stats = rep["real_probe_stats"]
            if not (stats["requested"] == stats["matched"] == stats["compared"]
                    and stats["skipped"] == 0):
                raise RuntimeError(f"real probe accounting mismatch: {stats}")
        synth_stats = rep["synth_probe_stats"]
        if not (synth_stats["requested"] == synth_stats["matched"]
                == synth_stats["compared_prefix"] == synth_stats["compared_perturb"]
                and synth_stats["skipped"] == 0):
            raise RuntimeError(f"synthetic probe accounting mismatch: {synth_stats}")
        rep["violations"] = viol[:50]
        rep["violation_count"] = len(viol)
        if viol:
            ds = [v["diff"] for v in viol if isinstance(v.get("diff"), float)]
            rep["worst_diff"] = max(ds) if ds else float("inf")
            rep["verdict"] = "rejected"
            rep["lookahead"] = True
        return rep
    except Exception as ex:  # fail closed
        rep.update({"verdict": "rejected", "lookahead": True,
                    "violation_count": max(int(rep["violation_count"]), 1),
                    "error": str(ex)[:300]})
        return rep
    finally:
        for p in tmp.glob("job_*"):
            p.unlink(missing_ok=True)
        for p in tmp.glob("*.npz"):
            p.unlink(missing_ok=True)
        try:
            tmp.rmdir()
        except OSError:
            pass


def certify_isolated(expression: str, synth_panel: Optional[pd.DataFrame] = None,
                     real_panel: Optional[pd.DataFrame] = None,
                     real_probe_dates: Optional[list[int]] = None,
                     tmp_dir: Optional[str] = None) -> dict:
    """Production certification: Restricted DSL over the explicit panel only.

    This API intentionally has no arbitrary-function hook. A fresh process clears inherited
    memory, but is not an I/O sandbox and cannot make arbitrary Python code trustworthy.
    """
    return _certify_isolated_impl(expression, synth_panel=synth_panel,
                                  real_panel=real_panel,
                                  real_probe_dates=real_probe_dates,
                                  tmp_dir=tmp_dir, func_ref=None)


def certify_isolated_test_only(func_ref: str, expression: str = "<test-only>",
                               synth_panel: Optional[pd.DataFrame] = None,
                               real_panel: Optional[pd.DataFrame] = None,
                               real_probe_dates: Optional[list[int]] = None,
                               tmp_dir: Optional[str] = None) -> dict:
    """Adversarial-test hook; reports are explicitly ineligible for production ledgers."""
    if not isinstance(func_ref, str) or not func_ref.strip():
        raise ValueError("test-only func_ref must be a non-empty import path")
    return _certify_isolated_impl(expression, synth_panel=synth_panel,
                                  real_panel=real_panel,
                                  real_probe_dates=real_probe_dates,
                                  tmp_dir=tmp_dir, func_ref=func_ref)


# ────────────────────────── 内存态 (自测/快速迭代用) ──────────────────────────

def certify(factor_fn: Callable[[pd.DataFrame], pd.DataFrame], expression: str,
            synth_panel: Optional[pd.DataFrame] = None,
            real_panel: Optional[pd.DataFrame] = None,
            f_full_precomputed: Optional[pd.DataFrame] = None) -> dict:
    """非隔离版 (同进程截断+扰动), 语义同 v1 但 eps 容差+全日期网格。
    仅供单元测试与快速迭代; 正式候选认证必须走 certify_isolated。"""
    eh = _sha256("expr", expression)
    rep = {"expression": expression, "expression_hash": eh, "lookahead_checked": True,
           "probe_subprocess": False, "tolerance_policy": "eps(64·eps·scale)",
           "verdict": "certified", "lookahead": False, "violation_count": 0,
           "worst_diff": 0.0, "violations": []}
    try:
        P = synth_panel if synth_panel is not None else make_synthetic_panel()
        _validate_panel(P, "certify")
        f_full = _validate_factor_output(factor_fn(P), P, "certify full")
        if f_full_precomputed is not None:
            f_pre = _validate_factor_output(f_full_precomputed, P, "precomputed full")
            a = f_pre.to_numpy(np.float64)
            b = f_full.to_numpy(np.float64)
            if _compare_row(a.ravel(), b.ravel(), eps_tol(a, b)):
                raise ValueError("预置因子与探针重算不一致 (绑定失败)")
        idx = P.index
        probes = _validate_probe_positions(range(len(P)), P, "certify synthetic")
        fv = f_full.to_numpy(np.float64)
        infmask = np.isinf(fv)
        viol = []
        if infmask.any():
            viol.append({"kind": "output_inf", "pos": -1, "n_inf": int(infmask.sum())})
        if not np.isfinite(fv).any():
            viol.append({"kind": "output_all_nonfinite", "pos": -1, "shape": list(fv.shape)})
        for d in probes:
            date_d = idx[d]
            cut_panel = P.loc[:date_d]
            f_cut = _validate_factor_output(factor_fn(cut_panel), cut_panel,
                                            f"certify cuts[{d}]")
            b = f_cut.iloc[-1].to_numpy(np.float64)
            a = fv[d]
            v = _compare_row(a, b, eps_tol(a, b))
            if v:
                viol.append({"kind": "truncation", "pos": d, **v})
        for d in probes[::8]:
            date_d = idx[d]
            arr = P.to_numpy(np.float64).copy()
            tail = np.flatnonzero(np.asarray(idx > date_d))
            rng = np.random.default_rng(1000 + d)
            fin = np.isfinite(arr[tail])
            arr[tail] = np.where(fin, arr[tail] + rng.normal(0, 1.0, arr[tail].shape), arr[tail])
            perturb_panel = pd.DataFrame(arr, index=idx, columns=P.columns)
            f_p = _validate_factor_output(factor_fn(perturb_panel), perturb_panel,
                                          f"certify perturb[{d}]")
            b = f_p.iloc[d].to_numpy(np.float64)
            a = fv[d]
            v = _compare_row(a, b, eps_tol(a, b))
            if v:
                viol.append({"kind": "future_perturb", "pos": d, **v})
        rep["violations"] = viol[:50]
        rep["violation_count"] = len(viol)
        if viol:
            ds = [v["diff"] for v in viol if isinstance(v.get("diff"), float)]
            rep["worst_diff"] = max(ds) if ds else float("inf")
            rep["verdict"] = "rejected"
            rep["lookahead"] = True
        return rep
    except Exception as ex:
        rep.update({"verdict": "rejected", "lookahead": True,
                    "violation_count": max(int(rep["violation_count"]), 1),
                    "error": str(ex)[:200]})
        return rep


if __name__ == "__main__":
    sys.exit(worker_main(sys.argv[1]))
