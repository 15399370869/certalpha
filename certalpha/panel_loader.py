"""真实缓存 → 宽表面板 + 数据质检 + 标签 (D3 真实数据联调核心).

缓存约定 (research_notes/exp_data/, 每股一个 CSV):
  * 两种 schema 并存, 按表头自动识别:
      - EM 格式: 日期/股票代码/开盘/收盘/最高/最低/成交量/成交额/振幅/涨跌幅/涨跌额/换手率
      - 新浪降级源格式: date/open/high/low/close/volume/amount/outstanding_share/turnover
  * 元数据文件 (csi300_codes.csv / fetch_status.csv) 首列非日期, 自动跳过
  * 价格为后复权 (hfq); 涨跌幅列与收盘价 pct_change 自洽 (加载时复验)
  * 成交量单位两源不一致 (手 vs 股)——因子只用比率 (volume/ts_mean), 单位无关

面板约定 (与 orchestrator.make_operator_env 的 MultiIndex 约定对齐):
  * 返回 MultiIndex(field, code) 宽表, 行=交易日升序
  * 停牌日价格 **NaN 保留, 禁止前向填充** (填充会伪造因子值)
  * 质检不过的股票剔除并记入 data_quality_report.json (数据卫生先行)

口径铁律:
  * 所有宽表共用并集交易日历, 行对齐; 截面每日有效数由调用方 (prescreen) 把关
"""
from __future__ import annotations

import json
import os
import re
import hashlib   # R14: 缓存键需要 (本文件旧版仅函数内局部导入, 模块级从未有)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# 字段映射: EM 表头 -> 规范名; 新浪表头 -> 规范名
_EM_COLS = {
    "日期": "date", "股票代码": "code", "开盘": "open", "收盘": "close",
    "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount",
}
_SINA_COLS = {
    "date": "date", "open": "open", "high": "high", "low": "low",
    "close": "close", "volume": "volume", "amount": "amount",
}

# 质检阈值 (写死为模块常量, 保证可审计)
MIN_TRADING_DAYS = 120          # 次新剔除: 上市 < 120 交易日不进截面
MAX_GAP_RATE = 0.50             # 缺口率上限: >50% 停牌/缺失剔除
MAX_LIMIT_JUMP_COUNT = 10       # |日收益|>21% 次数上限 (假复权跳变指纹)
JUMP_THRESHOLD = 0.21           # 超出 A 股任何板块涨跌停幅度上限 (>20%)


@dataclass
class StockQuality:
    code: str
    n_days: int = 0
    gap_rate: float = 0.0
    n_jumps: int = 0
    max_abs_ret: float = 0.0
    excluded: bool = False
    reason: str = ""


@dataclass
class PanelBundle:
    """一次加载的完整产物。"""

    panel: pd.DataFrame                 # MultiIndex(field, code), 行=日期升序
    close: pd.DataFrame                 # date × code (hfq)
    open_: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame
    amount: pd.DataFrame                # 成交额(元; 中性化流动性代理用, 可缺)
    codes: list[str]                    # 通过质检的代码(剔除后)
    excluded: list[StockQuality]        # 被剔除的股票与原因
    quality: dict                       # data_quality_report.json 内容
    meta: dict                          # 加载元信息(路径/时间/文件数)
    universe_mask: Optional[pd.DataFrame] = None  # date×code bool (P0 任务2)
    universe_type: str = "none"         # "point_in_time" | "snapshot_padded" | "none"


# ---------------------------------------------------------------------------
# 单文件解析
# ---------------------------------------------------------------------------

def _is_meta_file(df: pd.DataFrame) -> bool:
    """元数据文件 (csi300_codes/fetch_status) 首列不是日期 → 跳过。"""
    first = str(df.columns[0]).strip()
    if first.lower() in ("date", "日期"):
        return False
    return True


def _read_stock_csv(path: Path) -> Optional[pd.DataFrame]:
    """读单个股票 CSV, 归一化成 (date, open, high, low, close, volume) 长表。"""
    try:
        df = pd.read_csv(path)
    except Exception:  # noqa: BLE001 — 坏文件跳过, 计入质检
        return None
    if df.empty or _is_meta_file(df):
        return None
    cols = set(df.columns)
    if "日期" in cols or "股票代码" in cols:          # EM 格式
        df = df.rename(columns=_EM_COLS)
    elif "date" in cols:                            # 新浪降级格式
        df = df.rename(columns=_SINA_COLS)
    else:
        return None
    need = {"date", "open", "high", "low", "close", "volume"}
    if not need.issubset(df.columns):
        return None
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "close"]).sort_values("date")
    keep = ["date", "open", "high", "low", "close", "volume"]
    if "amount" in df.columns:                       # 成交额(中性化代理用, 可选字段)
        keep.append("amount")
    df = df[keep]
    return df


# ---------------------------------------------------------------------------
# 宽表构造
# ---------------------------------------------------------------------------

def panel_data_hash(cache_dir: str | Path) -> str:
    """G2(2026-09-08 第三轮审计): 面板级数据指纹 —— registry/seal 的 data_hash
    必须反映**实际装载的面板目录**, 而非固定的 exp_data。

    实锤: 旧 registry key 用 data_manifest_hash(CACHE_DIR=exp_data, 08-27 冻结),
    而挖掘/确认面板在 data/panel_cache/{zz1000,zz1000_plus_delisted_2018,...}
    —— 换整个数据集 data_hash 纹丝不动, "同数据版本"语义是假的。

    口径: 对目录下全部 CSV 的 (文件名, 大小, mtime 取整) 排序聚合 sha256。
    stat 级(毫秒), 对文件替换/增删敏感; 内容级防篡改仍由 MANIFEST 层负责。
    """
    import hashlib
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        return ""
    rows = []
    for fp in sorted(cache_dir.glob("*.csv")):
        st = fp.stat()
        rows.append(f"{fp.name}|{st.st_size}|{int(st.st_mtime)}")
    if not rows:
        return ""
    return hashlib.sha256(("\n".join(rows)).encode("utf-8")).hexdigest()


def _panel_cache_fingerprint(cache_dir: Path,
                             fields: tuple[str, ...],
                             min_listing_age: int,
                             pit_cache_dir: str | Path | None = None) -> dict:
    """缓存失效判据: CSV 数量+最大 mtime + PIT 目录指纹 + 参数 + 格式版本。

    注意: 不用逐文件 mtime(数据刷新会改 mtime 但内容不变, 导致
    缓存频繁失效); 也不用内容 hash(读全部文件求 hash 与解析同量级, 失去
    缓存意义)。数据被替换的场景由 MANIFEST/证书层负责, 缓存只是加速层。
    漏洞修复(R23 审计): universe_mask 依赖 PIT 成员文件, 其更新也必须使
    缓存失效 → 指纹纳入 PIT 目录 (数量+mtime)。v2: 解析逻辑若变更,
    bump 版本段即可强制全员失效。
    """
    import hashlib
    files = sorted(cache_dir.glob("*.csv"))
    if not files:
        return {"ok": False}
    max_mt = 0.0
    for f in files:
        try:
            max_mt = max(max_mt, f.stat().st_mtime)
        except OSError:
            return {"ok": False}
    pit_part = "nopit"
    try:
        from .pit_cache import CSINDEX_DIR
        pit_dir = Path(pit_cache_dir) if pit_cache_dir else CSINDEX_DIR
        if pit_dir.exists():
            pf = [p for p in pit_dir.rglob("*") if p.is_file()]
            pmt = max((p.stat().st_mtime for p in pf), default=0.0)
            pit_part = f"{len(pf)}|{pmt:.0f}"
    except Exception:  # noqa: BLE001 — PIT 不可用时降级, 不阻塞
        pass
    # G4: 退市主表(listing_master.csv)更新也必须使面板缓存失效(存活 mask 变了);
    # v3: build_panel 新增 delisting_alive_mask 接线, 强制全员失效重建。
    lm_part = "nolm"
    try:
        from ._paths import DATA_DIR
        lm = Path(DATA_DIR) / "listing_master.csv"
        if lm.exists():
            lm_part = f"lm{lm.stat().st_mtime:.0f}"
    except Exception:  # noqa: BLE001
        pass
    key = (f"{len(files)}|{max_mt:.0f}|{','.join(fields)}|"
           f"{min_listing_age}|{pit_part}|{lm_part}|v3")
    return {"ok": True, "fp": hashlib.sha1(key.encode()).hexdigest()}


def build_panel(cache_dir: str | Path,
                fields: tuple[str, ...] = ("close", "open", "high", "low", "volume", "amount"),
                min_listing_age: int = 60,
                pit_cache_dir: str | Path | None = None,
                use_cache: bool = True) -> PanelBundle:
    """加载缓存 → 宽表面板 + 质检 + 按日 universe_mask (P0 任务2).

    参数:
      cache_dir: HS300 后复权快照目录 (data/exp_data)
      min_listing_age: 上市满 N 日才可入选 (新股过滤)
      pit_cache_dir: PIT 数据缓存目录 (默认 data/pit_cache); 若不存在或无 xls,
                    则 universe_mask 仅按"有行情 + 上市满 N 日"过滤(降级模式)
      use_cache: R23 性能优化 — 解析结果 pickle 到 cache_dir/.panel_cache.pkl,
                 按 (CSV数量+最大mtime+参数) 指纹失效。892 文件 85s → 3s。
                 设 False 强制重解析。
    """
    cache_dir = Path(cache_dir)
    fp: dict = {"ok": False}
    # R14-安全 P1-9: 缓存迁出输入数据树 → 用户级应用缓存 (仅本用户可写),
    # 恶意 drop 进数据目录的 .panel_cache.pkl 永不反序列化; 旧树内缓存一律作废删除。
    legacy = cache_dir / ".panel_cache.pkl"
    if legacy.exists():
        try: legacy.unlink()
        except OSError: pass
    import tempfile
    appcache = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "certalpha_panel_cache"
    appcache.mkdir(parents=True, exist_ok=True)
    _ckey = hashlib.sha256(str(cache_dir.resolve()).encode()).hexdigest()[:16]
    cache_path = appcache / f"panel_cache.{_ckey}.pkl"
    if use_cache:
        try:
            fp = _panel_cache_fingerprint(cache_dir, fields, min_listing_age)
            if fp["ok"] and cache_path.exists():
                import pickle
                with open(cache_path, "rb") as fh:
                    blob = pickle.load(fh)
                if blob.get("fp") == fp["fp"]:
                    bundle = blob["bundle"]
                    bundle.meta["panel_cache"] = "hit"
                    return bundle
        except Exception:  # noqa: BLE001 — 缓存损坏/版本不符 → 静默重解析
            pass
    meta: dict = {
        "cache_dir": str(cache_dir),
        "files_scanned": 0, "files_loaded": 0, "files_skipped": 0,
    }
    long_dfs: list[pd.DataFrame] = []
    skipped: list[str] = []
    for path in sorted(cache_dir.glob("*.csv")):
        meta["files_scanned"] += 1
        df = _read_stock_csv(path)
        if df is None:
            skipped.append(path.name)
            meta["files_skipped"] += 1
            continue
        code = path.stem
        df["code"] = code
        long_dfs.append(df)
        meta["files_loaded"] += 1

    if not long_dfs:
        raise FileNotFoundError(f"{cache_dir} 下未找到可解析的股票 CSV")

    long = pd.concat(long_dfs, ignore_index=True)
    # 后复权自洽复验: 涨跌幅列未加载, 用 close 序列自身单调性兜底 (质检阶段查跳变)

    # ---- pivot 宽表: 行=日期升序, 列=code ----
    wide: dict[str, pd.DataFrame] = {}
    for fld in fields:
        sub = long[["date", "code", fld]].dropna(subset=[fld])
        w = sub.pivot_table(index="date", columns="code", values=fld, aggfunc="last")
        w = w.sort_index()
        wide[fld] = w

    # ---- 并集日历对齐: 全部字段统一行轴 ----
    all_dates = sorted(set().union(*[set(w.index) for w in wide.values()]))
    aligned = {fld: w.reindex(all_dates) for fld, w in wide.items()}
    for w in aligned.values():
        w.index = pd.DatetimeIndex(w.index)

    close = aligned["close"]
    panel = pd.concat(aligned.values(), axis=1, keys=list(aligned.keys()))
    panel.columns = pd.MultiIndex.from_tuples(
        [(f, c) for f in aligned.keys() for c in aligned[f].columns])
    panel = panel.sort_index(axis=1)

    # ---- 逐股质检 ----
    quality_rows, excluded = _quality_screen(close)
    meta["universe_before"] = int(close.shape[1])
    meta["universe_after"] = len([q for q in quality_rows if not q.excluded])

    bundle = PanelBundle(
        panel=panel,
        close=close,
        open_=aligned["open"],
        high=aligned["high"],
        low=aligned["low"],
        volume=aligned["volume"],
        amount=aligned.get("amount"),   # 可选字段(中性化代理用)
        codes=[q.code for q in quality_rows if not q.excluded],
        excluded=[q for q in quality_rows if q.excluded],
        quality=_quality_report_payload(quality_rows, aligned, meta),
        meta=meta,
    )

    # ---- P0 任务2: 按日 universe_mask ----
    # 尝试读 PIT 缓存; 缺失则降级(只过滤"有行情 + 上市满 N 日")
    try:
        from .pit_cache import (load_csindex_membership, build_universe_mask,
                                  CSINDEX_DIR, membership_universe_from_dir)
        pit_dir = Path(pit_cache_dir) if pit_cache_dir else CSINDEX_DIR
        # 按池隔离装载: zz1000 面板只吃 zz1000 快照, 不被 HS300 快照污染
        _univ_tag = membership_universe_from_dir(cache_dir)
        membership = load_csindex_membership(pit_dir, universe=_univ_tag)
        # 合并池(目录名含 delisted): 退市股在指数成分快照中无任何
        # 记录(指数公司不保留其历史成员) → 归属无证据, 豁免 PIT 成员
        # 规则(3), 仅按行情存在+上市年龄过滤; 退市日之后由 G4 存活 mask
        # 逐日剔除。这就是"存续偏误调整池"的落地机制。
        _ut = "pass" if "delisted" in str(cache_dir).lower() else "exclude"
        bundle.universe_mask = build_universe_mask(
            panel, membership=membership, min_listing_age=min_listing_age,
            unknown_treatment=_ut)
        bundle.meta["universe_pit_unknown_treatment"] = _ut
        # universe_type 判定(F3 修复): 不止看快照期数, 还须"首份快照覆盖回测起点"
        # 才有资格称 point_in_time。快照晚于面板首日 → 早期历史无 PIT 覆盖 → 降级。
        n_snapshots = membership["date"].nunique() if not membership.empty else 0
        if n_snapshots >= 2 and not membership.empty:
            first_snap = pd.Timestamp(membership["date"].min())
            panel_start = pd.Timestamp(panel.index[0])
            if first_snap <= panel_start:
                bundle.universe_type = "point_in_time"
            else:
                bundle.universe_type = "snapshot_padded"  # 首快照晚于回测起点
        elif n_snapshots == 1:
            bundle.universe_type = "snapshot_padded"
        else:
            bundle.universe_type = "snapshot_padded"       # 0 期(无 PIT 数据)降级
        # PIT 来源诚实降级(2026-09-08 时间轴切割): 事件流累计快照的
        # "纳入时点"是真 PIT(未来才纳入的票被正确剔除), 但旧快照源拿不到
        # "调出未退市"票的行情 → 池覆盖不完整 → 不得自称 point_in_time,
        # 标为 point_in_time_partial(存续偏误部分调整后), 并挂偏差声明。
        _mb_meta = pit_dir / f"{_univ_tag}_membership_meta.json"
        if (_mb_meta.exists()
                and bundle.universe_type == "point_in_time"):
            bundle.universe_type = "point_in_time_partial"
            try:
                import json as _json
                bundle.meta["pit_bias_note"] = _json.loads(
                    _mb_meta.read_text(encoding="utf-8")).get("bias_note", "")
            except Exception:  # noqa: BLE001
                bundle.meta["pit_bias_note"] = "事件流快照: 池覆盖不含调出未退市票"
        bundle.meta["universe_pit_universe_tag"] = _univ_tag
        bundle.meta["universe_pit_n_snapshots"] = int(n_snapshots)
        bundle.meta["universe_pit_first_snapshot"] = (
            str(membership["date"].min().date()) if not membership.empty else None)
        # 读数升级 #3: 幸存者偏差量级 —— snapshot_padded 模式下, "面板首日就有行情
        # 但首份 PIT 快照里不存在"的股票数占比, 即回测起点后被补进 universe 的
        # 幸存者股票占比(它们在起点时可能已退市/未入选, 行情回填造成幸存者偏差)。
        if bundle.universe_type == "snapshot_padded" and not membership.empty:
            try:
                first_snap = pd.Timestamp(membership["date"].min())
                snap_codes = set(
                    membership.loc[membership["date"] == first_snap, "code"].astype(str))
                _early = close.iloc[:min(20, len(close))]          # 起点附近有行情
                _live_at_start = set(_early.columns[(_early.notna().sum() >= 10)])
                _survivors = {c for c in _live_at_start
                              if str(c) not in snap_codes}
                bundle.meta["survivorship_gap"] = {
                    "universe_type": "snapshot_padded",
                    "n_live_at_start": len(_live_at_start),
                    "n_in_first_snapshot": len(snap_codes & _live_at_start),
                    "n_padded_back": len(_survivors),
                    "padded_share": round(len(_survivors) / max(len(_live_at_start), 1), 4),
                    "first_snapshot": str(first_snap.date()),
                    "note": "padded_share = 起点有行情但不在首份PIT快照的股票占比; "
                            ">0 即存在幸存者偏差, 正式结论须以 point_in_time 复核",
                }
            except Exception as _e:  # noqa: BLE001 — 读数失败不阻塞
                bundle.meta["survivorship_gap"] = {"error": str(_e)[:120]}
    except Exception as e:  # noqa: BLE001 — PIT 模块不可用时不阻塞主流程
        bundle.universe_mask = None
        bundle.universe_type = "none"
        bundle.meta["universe_pit_error"] = str(e)[:120]

    # G4 接线(2026-09-08 第三轮审计): delisting_alive_mask 此前定义但零调用,
    # 材料宣称"已入数据层"言过其实。现在 build_panel 默认逐日剔除 T≥退市日:
    # 幸存池(与退市主表交集 0)为 no-op, 池内混入退市/暂停股(如
    # zz1000_plus_delisted 合并面板)即自动生效 —— 退市剔除在闸门一之前完成。
    # 语义注: SH 源为"暂停上市日期"(含吸收合并等换股退市, 非全是破产踩雷);
    # 对可交易性而言暂停后同样不可交易, 逐日剔除口径保守正确。
    try:
        from .listing_master import delisting_alive_mask
        _codes = list(pd.Index(panel.columns.get_level_values(1)).unique())
        _alive = delisting_alive_mask(panel.index, _codes)
        _n_dead = int((~_alive).sum().sum())
        bundle.universe_mask = (_alive if bundle.universe_mask is None
                                else bundle.universe_mask & _alive)
        bundle.meta["delisting_mask"] = {
            "applied": True, "n_dead_cells": _n_dead,
            "n_pool_hit": int(sum(1 for c in _codes
                                  if not _alive[c].all())),
            "note": "退市主表(SZ终止+SH暂停)逐日剔除 T≥退市日; n_pool_hit>0 = 池含退市股",
        }
    except Exception as _e:  # noqa: BLE001 — 主表不可用(离线等)不阻塞
        bundle.meta["delisting_mask"] = {"applied": False,
                                         "error": str(_e)[:120]}

    # R23: 写面板缓存(仅当指纹可用)。写失败不阻塞主流程。
    if use_cache and fp.get("ok"):
        try:
            import pickle
            tmp = cache_path.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump({"fp": fp["fp"], "bundle": bundle}, fh,
                            protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(cache_path)
            bundle.meta["panel_cache"] = "written"
        except Exception:  # noqa: BLE001
            pass

    return bundle


# ---------------------------------------------------------------------------
# 质检
# ---------------------------------------------------------------------------

def _quality_screen(close: pd.DataFrame) -> tuple[list[StockQuality], list[StockQuality]]:
    """逐股质检: 缺口率 / 异常跳变 / 覆盖区间。

    跳变判定: 日收益 |r| > 21% (超出 A 股任何板块涨跌停幅度上限) 计一次。
    hfq 序列理论上无除权缺口, 高频跳变 = 假复权/脏数据指纹。
    """
    rets = close.pct_change()
    rows: list[StockQuality] = []
    for code in close.columns:
        px = close[code].dropna()
        n_days = int(close[code].notna().sum())
        # gap_rate 在股票自身上市区间内计算(首末有效日之间的面板日历缺失率)。
        # 旧口径按全面板日历算: 晚上市股上市前全是 NaN → 误判"缺口率过高"
        # (2026-09-06 实锤: ZZ1000 全区间面板 719/1000 只被误杀, 其中多为
        # 2017 后上市的小票; 旧 285 只池全是 2015 前老票所以从未暴露)。
        if len(px) >= 2:
            span = close.index.searchsorted(px.index[-1]) \
                - close.index.searchsorted(px.index[0]) + 1
            gap_rate = float(1.0 - min(n_days / max(span, 1), 1.0))
        else:
            gap_rate = 1.0
        r = rets[code].dropna()
        n_jumps = int((r.abs() > JUMP_THRESHOLD).sum())
        max_abs = float(r.abs().max()) if len(r) else 0.0

        reasons = []
        if n_days < MIN_TRADING_DAYS:
            reasons.append(f"次新/样本过短({n_days}<{MIN_TRADING_DAYS})")
        if gap_rate > MAX_GAP_RATE:
            reasons.append(f"缺口率过高({gap_rate:.1%}>{MAX_GAP_RATE:.0%})")
        if n_jumps > MAX_LIMIT_JUMP_COUNT:
            reasons.append(f"异常跳变过多({n_jumps}>{MAX_LIMIT_JUMP_COUNT}次>21%)")
        rows.append(StockQuality(
            code=code, n_days=n_days, gap_rate=round(gap_rate, 4),
            n_jumps=n_jumps, max_abs_ret=round(max_abs, 4),
            excluded=bool(reasons), reason="; ".join(reasons),
        ))
    excluded = [r for r in rows if r.excluded]
    return rows, excluded


def _quality_report_payload(rows: list[StockQuality], aligned: dict[str, pd.DataFrame],
                            meta: dict) -> dict:
    """组装 data_quality_report.json 内容。"""
    close = aligned["close"]
    daily_cov = close.notna().mean(axis=1)          # 截面覆盖率时序
    n_excluded = len([r for r in rows if r.excluded])
    return {
        "generated": pd.Timestamp.now().isoformat(timespec="seconds"),
        "meta": meta,
        "thresholds": {
            "min_trading_days": MIN_TRADING_DAYS,
            "max_gap_rate": MAX_GAP_RATE,
            "max_limit_jump_count": MAX_LIMIT_JUMP_COUNT,
            "jump_threshold": JUMP_THRESHOLD,
            "note": "跳变阈值>21%超出A股任何板块涨跌停幅度上限; hfq序列不应有除权缺口",
        },
        "universe": {
            "before": int(close.shape[1]),
            "after": int(close.shape[1]) - n_excluded,
            "excluded_count": n_excluded,
        },
        "excluded": [
            {"code": r.code, "n_days": r.n_days, "gap_rate": r.gap_rate,
             "n_jumps": r.n_jumps, "max_abs_ret": r.max_abs_ret, "reason": r.reason}
            for r in rows if r.excluded
        ],
        "coverage": {
            "calendar_days": int(len(close.index)),
            "first_day": str(close.index[0].date()),
            "last_day": str(close.index[-1].date()),
            "daily_coverage": {
                "mean": round(float(daily_cov.mean()), 4),
                "min": round(float(daily_cov.min()), 4),
                "min_date": str(daily_cov.idxmin().date()),
                "p1": round(float(daily_cov.quantile(0.01)), 4),
            },
            "coverage_quantiles": {
                f"q{i}": round(float(daily_cov.quantile(i / 100)), 4)
                for i in (1, 5, 25, 50, 75, 95, 99)
            },
        },
        "per_stock": [
            {"code": r.code, "n_days": r.n_days, "gap_rate": r.gap_rate,
             "n_jumps": r.n_jumps, "max_abs_ret": r.max_abs_ret}
            for r in rows
        ],
    }


# ---------------------------------------------------------------------------
# 标签与截面守卫
# ---------------------------------------------------------------------------

def restrict_forward_returns(fwd: pd.DataFrame, evaluation_index: pd.Index,
                             horizon: int) -> pd.DataFrame:
    """Discard labels requiring observations after the evaluation boundary.

    The input index must be a contiguous slice of the original trading-day
    index; otherwise counting rows cannot establish when labels mature.
    """
    if not isinstance(fwd, pd.DataFrame) or fwd.index.has_duplicates or not fwd.index.is_monotonic_increasing:
        raise ValueError("forward return dates must be unique and increasing")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    idx = pd.Index(evaluation_index)
    if idx.empty or idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError("evaluation dates must be nonempty, unique and increasing")
    positions = fwd.index.get_indexer(idx)
    if (positions < 0).any() or (len(positions) > 1 and not np.all(np.diff(positions) == 1)):
        raise ValueError("evaluation dates must be a contiguous slice of the source calendar")
    result = fwd.loc[idx].copy()
    result.iloc[-min(horizon, len(result)):] = np.nan
    return result


def build_fwd_returns(
    close: pd.DataFrame,
    horizon: int = 5,
    open_: Optional[pd.DataFrame] = None,
    timing: str = "next_open",
) -> pd.DataFrame:
    """前视标签(因子 IC 的基准收益).

    两种口径 (timing):
      * "next_open" (默认, 正式运行强制口径):
            fwd = close.shift(-h) / open_.shift(-1) - 1
        信号用 close(t) → 下个开盘 open(t+1) 成交 → 持有 h 日 →
        在 close(t+h) 平仓。这与 tail_portfolio_metrics 的多头尾部组合
        成交口径完全一致(enter next-open, exit close), 是"可交易"的 IC 标签。
        需传入 open_(停牌日 NaN 同样保留, 与面板约定一致)。
        缺 open_ 直接抛错(fail-closed)——禁止"忘记传 open_ 就静默回退"。
      * "close_to_close" (仅显式 opt-in, 合成 demo / 向后兼容):
            fwd = close.shift(-h) / close - 1
        信号用 close(t), 但标签也用 close —— 含不可捕获的隔夜跳空,
        与真实成交不符(收盘信号只能在下个开盘成交), 与 tail 组合成交口径
        不一致(标签/成交时序错位), 正式运行禁用。

    真实性守卫:
      * 停牌日 (close/open 为 NaN) → 标签 NaN (不可交易的预测无意义)
      * 样本尾部不足 h 日 → 标签 NaN
    不做任何填充; 与面板 NaN 约定一致。
    """
    if timing == "next_open":
        if open_ is None:
            raise ValueError("timing='next_open'(正式运行强制口径) 需传入 open_ 面板; "
                             "close_to_close 仅显式 opt-in(合成demo/向后兼容)")
        if not close.index.equals(open_.index) or \
           not close.columns.equals(open_.columns):
            raise ValueError("close 与 open_ 日期/列轴必须对齐")
        fwd = close.shift(-horizon) / open_.shift(-1) - 1.0
    elif timing == "close_to_close":
        fwd = close.shift(-horizon) / close - 1.0
    else:
        raise ValueError(f"未知 timing: {timing!r} (须 close_to_close|next_open)")
    return fwd


def stock_history_mask(close: pd.DataFrame, min_days: int = MIN_TRADING_DAYS) -> pd.Series:
    """次新剔除掩码: 上市 < min_days 交易日的股票返回 False。"""
    return close.notna().sum() >= min_days
