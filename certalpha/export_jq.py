"""聚宽策略导出 — L5 可选接口 (评审建议#6: 证明闭环能落地即可).

从池台账读取幸存因子, 生成**可直接整文件粘贴进聚宽 jqboson 引擎**的完整策略。
P2-2: translate_expression 从占位升级为 ast 解析翻译器——白名单算子逐节点
平移为聚宽 pandas 代码; 无法平移的算子(如 slp 逐股递推)显式拒绝, 不输出坏代码。

P1 (本轮): 生成的代码从"骨架"升级为"完整可运行策略"——按 joinquant-deployment /
joinquant-order-api-compat 两技能的坑位表, 内置:
  * 下单 API 探测层 + 降级链(order_target_percent→target_value→value→target→order)
  * get_price 三态适配(标准 MultiIndex / jqboson 单字段长表 pivot / 单层)
  * 分批取数(100 只/批, 300 只/批在 jqboson 易异常)
  * set_benchmark / use_real_price / avoid_future_data / set_order_cost
  * 涨跌停(high_limit/low_limit) + 停牌(paused) + ST + NaN 价四重下单守卫
  * run_daily(time="open") 保证 T 日信号 T+1 成交
  * 调仓异常 traceback 打印(不静默吞错)

P0 (本轮): normalize_expression 修复全角标点导致的编译失败
  (如 "expression 语法错误: invalid character '：' (U+FF1A)")。
  LLM 输出常混入全角冒号/括号/逗号/引号与 markdown 围栏, 此前直接进
  ast.parse 即崩。现在导出与校验前先归一为半角 ASCII。
"""
from __future__ import annotations

import ast
import json
import re
import unicodedata
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------
# 表达式归一化 (P0: 全角/智能引号/markdown 围栏 → 半角可解析)
# ---------------------------------------------------------------------------

# 全角 → 半角映射(仅标点; NFKC 已覆盖大部分, 这里补齐 NFKC 不转换的字符)
_FULLWIDTH_FIX = {
    "：": ":", "；": ";", "，": ",", "。": ".", "、": ",",
    "（": "(", "）": ")", "【": "[", "】": "]", "〔": "(", "〕": ")",
    "｛": "{", "｝": "}", "＜": "<", "＞": ">", "＝": "=",
    "＋": "+", "－": "-", "＊": "*", "／": "/", "％": "%",
    "＾": "^", "｜": "|", "＼": "\\", "＿": "_",
    "‘": "'", "’": "'", "“": '"', "”": '"', "〝": '"', "〞": '"',
    "＇": "'", "＂": '"',
    "　": " ",           # 全角空格
    "﹑": ",", "･": ".",
    "–": "-", "—": "-", "―": "-", "‐": "-",
    "​": "", "‌": "", "‍": "", "﻿": "",   # 零宽/BOM
}

# markdown 代码围栏与常见包裹噪声
_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)


def normalize_expression(expression: str) -> str:
    """把 LLM/人工输入的表达式归一为可被 ast.parse 的半角 ASCII 形式。

    步骤: 去 markdown 围栏 → NFKC 归一 → 全角标点映射 → 去首尾空白与换行。
    只做字符级归一, 不改变语义(不猜括号、不补算子)。
    """
    if not expression:
        return ""
    s = str(expression)
    s = _FENCE_RE.sub("", s)                       # ```python ... ``` 围栏
    s = unicodedata.normalize("NFKC", s)           # 全角字母数字/部分标点
    for fw, half in _FULLWIDTH_FIX.items():
        if fw in s:
            s = s.replace(fw, half)
    s = s.replace("\r\n", "\n").replace("\n", " ")  # 多行折叠为单行
    s = re.sub(r"\s+", " ", s).strip()
    # 去掉尾部标点残留(LLM 常把表达式写成 "rank(...)。" / "rank(...):")
    # 注: 冒号/分号/逗号在 eval 表达式中均无合法尾部语义, 可安全剥离
    s = s.rstrip("。；;，,、:： ")
    return s


# ---------------------------------------------------------------------------
# 策略模板 (完整可粘贴; 占位符用 {name} 与 {{literal_brace}} 转义)
# ---------------------------------------------------------------------------

TEMPLATE = '''# -*- coding: utf-8 -*-
"""
CertAlpha_{strategy_name} — AI 因子挖掘闭环导出的聚宽回测策略
==========================================================================
本文件由 CertAlpha 从幸存因子池自动生成于 {generated}。
幸存因子 {n_factors} 个: {factor_ids}
# CertAlpha 因子表达式: {expr_marker}
每个因子均已通过: 前视检测 → 预筛(RankIC/ICIR/覆盖度/换手) → 严格确认
(DSR 多重检验 / PBO 过拟合概率 / walk-forward 分段 / holdout 一次性封存终审)。

策略说明:
- 因子表达式由 CertAlpha 白名单算子逐节点平移为聚宽 pandas 代码
- 多因子横截面 z-score 等权合成打分, 取分数 Top{top_n} 持仓
- 调仓: 每日开盘执行 → T 日信号 T+1 成交(杜绝当日收盘算信号当日成交)
- 下单守卫: 涨停/跌停/停牌/ST/异常价 五重拦截, 任一命中即跳过该标的

回测设置: 基准 {benchmark}, 建议区间 {suggested_start} ~ {suggested_end}
初始资金: 100 万; 手续费 万2.5 双边 + 卖出印花税 千1, 最低 5 元

⚠ 风险提示: 历史回测不代表未来收益; 本策略不构成投资建议, 不会自动实盘。
"""
import numpy as np
import pandas as pd
import traceback

try:
    import jqdata
except Exception:
    jqdata = None

# ═══════════ 策略参数 ═══════════
# STOCK_POOL: list[str] = 固定代码池; str(以 .XSHG/.XSHE 结尾) = 指数代码,
# 每个调仓日经 get_index_stocks 动态取当期成分(防成分调整未来函数)。
STOCK_POOL = {stock_list!r}
TOP_N = {top_n}
LOOKBACK = {max_window}          # 因子最大回看窗口(交易日), 由表达式自动推导
FIELDS = {fields_list!r}
BATCH_SIZE = 100                 # 每批取数只数(300 只/批在 jqboson 易异常)
BENCHMARK = "{benchmark}"

# ═══════════ 下单 API 探测层 + 降级链 (joinquant-order-api-compat) ═══════════
_order_api = None


def _probe_order_api():
    """聚宽交易函数并非全局注入, 需探测后再用; 按精度从高到低降级。"""
    candidates = ["order_target_percent", "order_target_value",
                  "order_value", "order_target", "order"]
    found = []
    for n in candidates:
        fn = globals().get(n)
        if fn is not None and callable(fn):
            found.append(("global", n, fn))
    if jqdata is not None:
        for n in candidates:
            fn = getattr(jqdata, n, None)
            if fn is not None and callable(fn):
                found.append(("jqdata", n, fn))
    return found


def _init_order_api():
    global _order_api
    _order_api = _probe_order_api()
    if _order_api:
        log.info("[下单API] 探测到: %s", [(s, n) for s, n, _ in _order_api])
    else:
        log.warn("[下单API] 未探测到任何交易函数, 下单将被跳过")


def _price_for_order(security):
    """当前可成交价: 优先 last_price, 回退 attribute_history。"""
    try:
        d = get_current_data()[security]
        if d.last_price:
            return float(d.last_price)
    except Exception:
        pass
    try:
        ah = attribute_history(security, 1, "1d", fields=["close"])
        return float(ah["close"].iloc[-1])
    except Exception:
        return 0.0


def _order_to_target_percent(context, security, pct):
    """按目标仓位比例下单, 沿降级链尝试直到成功。"""
    global _order_api
    if _order_api is None:
        _order_api = _probe_order_api()
    if not _order_api:
        log.error("[下单失败] 无可用交易API: %s pct=%.4f", security, pct)
        return None
    total = context.portfolio.total_value
    for source, name, fn in _order_api:
        try:
            if name == "order_target_percent":
                return fn(security, pct)
            if name in ("order_target_value", "order_value"):
                return fn(security, total * pct)
            price = _price_for_order(security)
            if price > 0:
                return fn(security, int(total * pct / price / 100) * 100)
        except Exception as e:
            log.debug("[下单 %s.%s 失败: %s]", source, name, e)
            continue
    log.error("[下单失败] 所有API均失败: %s", security)
    return None


# ═══════════ 行情获取: 三态适配 + 分批 (joinquant-deployment) ═══════════
def get_panels(stocks, count, end_date, fields=("close",)):
    """get_price → {{field: date×code 宽表}}。

    兼容三种返回形态: 标准 MultiIndex(field, code) / jqboson 单字段长表
    (含 code 列, 需 pivot) / 单层宽表。注意 get_price 不支持 turnover/amount
    作为 field, 需要成交额请用 money 或另行取数。
    """
    if not stocks:
        return {{}}
    h = get_price(stocks, count=count, end_date=end_date,
                  frequency="daily", fields=list(fields), panel=False)
    if h is None or len(h) == 0:
        return {{}}
    out = {{}}
    if "code" in h.columns:
        for f in fields:
            try:
                out[f] = h.pivot_table(index="time", columns="code", values=f)
            except Exception as e:
                log.warn("[长表pivot] %s 失败: %s", f, e)
    elif isinstance(h.columns, pd.MultiIndex):
        for f in fields:
            out[f] = h[f]
    else:
        out[fields[0]] = h
    return {{k: v.sort_index() for k, v in out.items() if v is not None}}


def get_close_panel(stocks, count, end_date, fields=("close",)):
    """分批取行情并横向拼接为完整宽表。"""
    out = {{f: [] for f in fields}}
    for i in range(0, len(stocks), BATCH_SIZE):
        p = get_panels(stocks[i:i + BATCH_SIZE], count, end_date, fields=fields)
        for f in fields:
            if f in p:
                out[f].append(p[f])
    return {{f: pd.concat(v, axis=1).sort_index()
             for f, v in out.items() if v}}


# ═══════════ 因子打分 (表达式 → 聚宽 pandas, 逐节点平移) ═══════════
def _resolve_pool(context):
    """解析股票池: 指数代码字符串 → 当期成分股(每调仓日刷新, PIT 正确);
    列表 → 原样。模块层不能调 get_index_stocks(context 不存在, NameError)。"""
    if isinstance(STOCK_POOL, str):
        return get_index_stocks(STOCK_POOL, date=context.previous_date)
    return list(STOCK_POOL)


def _prefetch(context):
    """initialize 一次性预取全回测期行情 → g.panels(每字段 date×code 宽表)。

    把每个调仓日的 get_price 分批请求(5000+ 次)压缩为 initialize 的
    1~2 轮批量请求; execute 只做 g.panels[f].loc[:previous_date].tail(LOOKBACK+5)
    内存切片, 日耗从 ~分钟级降到毫秒级。
    未来数据纪律: initialize 以 context.run_params.end_date 为终点整段取数,
    get_price 会返回"未来"段, 因此 must set_option('avoid_future_data', False);
    无未来函数由 execute 的切片纪律保证 —— 永远只取 loc[:previous_date] 之前的
    行(含当日盘前可见的 previous_date), 预取的尾部未来段从不进入因子计算。
    """
    start = getattr(context.run_params, "start_date", None)
    end = getattr(context.run_params, "end_date", None)
    stocks = _resolve_pool(context)
    if not stocks:
        log.error("[预取] 股票池为空")
        g.panels = {{}}
        return
    # 每字段整段分批预取(按日期区间而非 count, 覆盖全部回测日)
    out = {{f: [] for f in FIELDS}}
    for i in range(0, len(stocks), BATCH_SIZE):
        batch = stocks[i:i + BATCH_SIZE]
        try:
            h = get_price(batch, start_date=start, end_date=end,
                          frequency="daily", fields=list(FIELDS), panel=False)
        except Exception as e:
            log.warn("[预取] 批次 %d 失败: %s", i // BATCH_SIZE, str(e)[:80])
            continue
        if h is None or len(h) == 0:
            continue
        if "code" in h.columns:                    # jqboson 长表 → pivot
            for f in FIELDS:
                try:
                    out[f].append(h.pivot_table(index="time", columns="code",
                                                values=f))
                except Exception as e:
                    log.warn("[预取 pivot] %s: %s", f, str(e)[:60])
        elif isinstance(h.columns, pd.MultiIndex):
            for f in FIELDS:
                if f in h.columns.get_level_values(0):
                    out[f].append(h[f])
        else:                                      # 单层宽表(单字段)
            out[FIELDS[0]].append(h)
    g.panels = {{f: pd.concat(v, axis=1).sort_index()
                for f, v in out.items() if v}}
    _n = {{k: v.shape for k, v in g.panels.items()}}
    log.info("[预取] 完成 %s | 用时见回测总耗时; 池 %d 只", _n, len(stocks))


def _slice_panels(previous_date):
    """execute 的唯一数据入口: 预取面板按日切片(严格不越 previous_date)。

    返回 {{field: date×code}} 或 {{}}。tail(LOOKBACK+5) 保持与逐日取数
    完全相同的窗口宽度 → 因子值与逐日取数口径逐位一致。
    """
    win = LOOKBACK + 5
    out = {{}}
    for f, df in getattr(g, "panels", {{}}).items():
        if df is None or len(df) == 0:
            continue
        sub = df.loc[:previous_date].tail(win)
        if len(sub):
            out[f] = sub
    return out


def compute_scores(context):
    """返回 Series(index=股票代码, value=合成得分), 停牌/缺数据为 NaN。

    数据一律来自 initialize 预取的 g.panels(_slice_panels 切片),
    本函数不再发起任何 get_price 请求。
    """
    panels = _slice_panels(context.previous_date)
    close = panels.get("close")
    if close is None or close.shape[1] == 0:
        log.warn("[打分] close 面板为空(预取缺失或日期越界), 跳过")
        return None
    volume = panels.get("volume")
    if volume is None:
        volume = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    high = panels.get("high")
    low = panels.get("low")
    # DSL amount = 聚宽 money(成交额); total_mv 用股本×历史价近似重建
    amount = panels.get("money")
    if amount is None:
        amount = volume          # money 缺失退化为 volume(仅保活)
    total_mv = _build_total_mv(context, close)
    if total_mv is None:
        total_mv = close         # 市值面板构建失败退化为 close(近似, 仅保活)
    scores = pd.Series(0.0, index=close.columns)
    n_used = 0.0
{expr_block}
    if n_used == 0:
        return None
    return scores / n_used


# ═══════════ 可交易性判定 (四重守卫) ═══════════
def _tradable(security, side="buy"):
    """side=buy 拦涨停/停牌/ST/异常价; side=sell 拦跌停/停牌。"""
    try:
        d = get_current_data()[security]
    except Exception:
        return False
    if d.paused:
        return False
    if side == "buy" and d.is_st:
        return False
    price = d.last_price
    if price is None or not np.isfinite(price) or price <= 0:
        return False
    if side == "buy" and d.high_limit is not None and price >= d.high_limit:
        return False
    if side == "sell" and d.low_limit is not None and price <= d.low_limit:
        return False
    return True


# ═══════════ total_mv 面板近似重建 (仅 total_mv 类因子使用; 常驻无害) ═══════════
def _build_total_mv_full(context):
    """initialize 预构建全期市值宽表(一次 get_fundamentals, 不逐日调用)。

    当日截面总市值(亿元) / 当日价 × 基准价回推历史市值(股本不变假设,
    对排名型因子足够)。valuation.code.in_ 在部分引擎不可用时退化为
    全市场取数再 reindex(结果等价, 只是多取些行)。失败返回 None。
    """
    close = (getattr(g, "panels", {{}}) or {{}}).get("close")
    if close is None or len(close) == 0:
        return None
    try:
        from jqdata import get_fundamentals, valuation, query
        codes = close.columns.tolist()
        q = query(valuation.code, valuation.market_cap)
        try:
            q = q.filter(valuation.code.in_(codes))     # 标准路径
        except Exception:                               # in_ 不可用 → 全市场取
            q = query(valuation.code, valuation.market_cap)
        cap = get_fundamentals(q, date=close.index[-1].date())
        if cap is None or len(cap) == 0:
            return None
        cap_s = cap.drop_duplicates("code").set_index("code")["market_cap"]
        cap_s = cap_s.reindex(codes)                    # 对齐到股票池(缺失=NaN)
        if cap_s.isna().all():
            return None
        cap_df = pd.DataFrame(
            np.tile(cap_s.to_numpy(dtype=float), (len(close), 1)),
            index=close.index, columns=close.columns)
        base_px = close.iloc[-1]
        return cap_df * (close / (base_px + 1e-12))     # 亿元×(历史价/基准价)
    except Exception as e:
        log.warn("[total_mv] 市值面板预构建失败: %s", e)
        return None


def _build_total_mv(context, close):
    """兼容入口: 返回预构建的全期市值面板切片(不发起任何请求)。"""
    full = getattr(g, "total_mv_full", None)
    if full is None:
        return close           # 预构建失败退化为 close 近似(仅保活)
    sub = full.loc[:context.previous_date].tail(len(close))
    return sub if len(sub) else close


# ═══════════ 初始化 ═══════════
def initialize(context):
    set_benchmark(BENCHMARK)
    set_option("use_real_price", True)
    # avoid_future_data 必须关: initialize 一次性预取整段回测期行情(含"未来"段),
    # 无未来函数由 _slice_panels 的切片纪律保证(永远 loc[:previous_date])。
    # 若保持 True, initialize 的整段 get_price 会被引擎拒绝(FutureDataError)。
    set_option("avoid_future_data", False)
    set_order_cost(OrderCost(open_tax=0, close_tax=0.001,
                             open_commission=0.00025, close_commission=0.00025,
                             min_commission=5), type="stock")
    _init_order_api()
    _prefetch(context)                  # 一次性预取全期行情 → g.panels
    g.total_mv_full = _build_total_mv_full(context)   # 全期市值面板(一次取数)
    g.prev_targets = set()
    run_daily(execute, time="open")     # 只在开盘执行 → 天然下一bar成交


# ═══════════ 调仓主逻辑 ═══════════
def execute(context):
    try:
        _execute_impl(context)
    except Exception:
        log.error("[异常] 调仓崩溃 %s:\\n%s", context.previous_date,
                  traceback.format_exc())


def _execute_impl(context):
    scores = compute_scores(context)
    if scores is None or scores.dropna().empty:
        log.info("[调仓] 无有效打分, 跳过")
        return
    scores = scores.dropna()
    targets_all = list(scores.sort_values(ascending=False).index[:TOP_N])
    targets = [s for s in targets_all if _tradable(s, "buy")]
    if not targets:
        log.info("[调仓] 目标全部不可交易, 跳过")
        return

    # 卖出: 不在目标集合的持仓(跌停/停牌卖不掉由守卫跳过, 次日重试)
    for s in list(context.portfolio.positions.keys()):
        if s not in targets and _tradable(s, "sell"):
            _order_to_target_percent(context, s, 0)

    # 买入: 等权分配(留 2% 现金缓冲)
    weight = 0.98 / len(targets)
    for s in targets:
        _order_to_target_percent(context, s, weight)
    g.prev_targets = set(targets)
    log.info("[调仓] %s: 目标 %d 只(候选 %d), 单只权重 %.4f",
             context.previous_date, len(targets), len(targets_all), weight)


def handle_data(context, data):
    pass
'''


# ---------------------------------------------------------------------------
# 表达式 → 聚宽 pandas 代码 (ast 翻译器, P2-2)
# ---------------------------------------------------------------------------

VARS = {"close", "volume", "high", "low", "amount", "total_mv"}
# get_price 支持的行情字段映射(DSL名 → 聚宽field); total_mv 不走 get_price,
# 由 _build_total_mv 用 get_fundamentals(valuation.market_cap) 近似重建。
_PRICE_FIELD_MAP = {"amount": "money"}
_ARITY = {"rank": 1, "abs": 1, "delay": 2, "ts_mean": 2, "ts_std": 2,
          "ts_delta": 2, "corr": 3,
          "ts_sum": 2, "ts_max": 2, "ts_min": 2, "ts_quantile": 3,
          "ts_count": 2, "ema": 2, "sign": 1, "ts_rank": 2,
          "idx_max": 2, "idx_min": 2, "wma": 2, "clip": 3}
JQ_OPS = {
    "rank": lambda x: f"({x}).rank(axis=1)",
    "delay": lambda x, d: f"({x}).shift({d})",
    "ts_mean": lambda x, w: f"({x}).rolling({w}).mean()",
    "ts_std": lambda x, w: f"({x}).rolling({w}).std()",
    "ts_delta": lambda x, d: f"({x}).diff({d})",
    "corr": lambda a, b, w: f"({a}).rolling({w}).corr({b})",
    "abs": lambda x: f"({x}).abs()",
    # R18 扩展包中可平移为聚宽 pandas 原生/轻量 lambda 的算子
    "ts_sum": lambda x, w: f"({x}).rolling({w}).sum()",
    "ts_max": lambda x, w: f"({x}).rolling({w}).max()",
    "ts_min": lambda x, w: f"({x}).rolling({w}).min()",
    "ts_quantile": lambda x, w, q: f"({x}).rolling({w}).quantile({q})",
    "ts_count": lambda x, w: f"({x}).rolling({w}, min_periods=1).count()",
    "ema": lambda x, w: f"({x}).ewm(span={w}, min_periods={w}).mean()",
    "sign": lambda x: f"np.sign({x})",
    "clip": lambda x, lo, hi: f"({x}).clip(lower={lo}, upper={hi})",
    # ts_rank 语义对齐 orchestrator.ts_rank_panel: (win<=cur).sum()/n_valid, 并列值全计;
    #   不可用 rolling.rank(pct=True)(method='average' 并列取平均, 与回测口径漂移)。
    #   口径用 ~np.isnan(与 orchestrator 的 valid=~np.isnan 一字对齐, 非 isfinite)
    "ts_rank": lambda x, w: (f"({x}).rolling({w}, min_periods=1).apply("
                             f"lambda a: np.nan if (len(a) < {w} or np.isnan(a[-1])) else "
                             f"(a <= a[-1]).sum() / (~np.isnan(a)).sum(), raw=True)"),
    # idx_max/idx_min: 全 NaN 窗口(长期停牌)时置 NaN, 避免 np.nanargmax 抛 ValueError;
    #   min_periods=1 + len(a)==w 守卫: 对齐 orchestrator 前 w-1 天 NaN + NaN 感知滑窗
    "idx_max": lambda x, w: (f"({x}).rolling({w}, min_periods=1).apply("
                             f"lambda a: ({w} - int(np.nanargmax(a))) "
                             f"if (len(a) == {w} and (~np.isnan(a)).any()) else np.nan, raw=True)"),
    "idx_min": lambda x, w: (f"({x}).rolling({w}, min_periods=1).apply("
                             f"lambda a: ({w} - int(np.nanargmin(a))) "
                             f"if (len(a) == {w} and (~np.isnan(a)).any()) else np.nan, raw=True)"),
    "wma": lambda x, w: (f"({x}).rolling({w}).apply("
                         f"lambda a: np.nan if np.isnan(a).any() else "
                         f"np.average(a, weights=np.arange(1, {w} + 1)), raw=True)"),
}
_BINOP = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
          ast.Mod: "%", ast.Pow: "**"}
_UNARY = {ast.USub: "-", ast.UAdd: "+"}
UNTRANSLATABLE = {
    "slp": "slp 为逐股递推算法(拐点分段), 无法平移为聚宽 pandas 原生算子; "
           "请改用 rank/delay/ts_mean/ts_std/ts_delta/corr 构造等价假设",
    "resi": "resi 为窗口内 OLS 末端残差, 聚宽引擎无对应原生算子; "
            "请改用 ts_delta/ts_std 构造近似(如 close/ts_mean(close,w)-1)",
    "rsquare": "rsquare 为窗口内 OLS 拟合优度, 聚宽引擎无对应原生算子; "
               "请改用 ts_std/corr 构造趋势质量代理",
}


def _translate(node) -> str:
    if isinstance(node, ast.Expression):
        return _translate(node.body)
    if isinstance(node, ast.Call):
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if name is None:
            raise ValueError("仅支持直接函数调用(如 rank(...))")
        if name in UNTRANSLATABLE:
            raise ValueError(f"表达式含不可平移算子 {name}: {UNTRANSLATABLE[name]}")
        op = JQ_OPS.get(name)
        if op is None:
            raise ValueError(f"表达式含白名单外算子: {name!r}")
        args = [_translate(a) for a in node.args]
        if len(args) != _ARITY[name]:
            raise ValueError(f"算子 {name} 参数个数应为 {_ARITY[name]}, 实际 {len(args)}")
        return op(*args)
    if isinstance(node, ast.Name):
        if node.id not in VARS:
            # G14 (用户贴文方案, 2026-10-06): 基本面字段本地 PIT 回测可用,
            # 但聚宽侧缺 PIT 财务取数适配器 → 明确阻断导出, 不生成错误策略。
            from .factor_contract import FUNDAMENTAL_FIELDS
            if node.id in FUNDAMENTAL_FIELDS:
                raise ValueError(
                    f"聚宽策略导出暂不支持基本面字段 {node.id!r}: 本地 PIT 回测可用, "
                    f"但聚宽侧尚无 PIT 财务取数适配器(按公告日截面/报告期对齐/缓存), "
                    f"为防止生成会用最新财务值回填历史的错误策略, 导出被明确阻断; "
                    f"当前聚宽导出支持字段: {sorted(VARS)}")
            raise ValueError(f"表达式引用未定义变量: {node.id!r}(仅允许 {sorted(VARS)})")
        return node.id
    if isinstance(node, ast.Constant):
        # R22 加固: 仅允许数值常量(拒绝字符串/布尔/None 等任意字面量),
        # 与 orchestrator._validate_expression_ast 同策略 — 字符串常量可能
        # 携带危险载荷注入生成的聚宽代码。
        if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
            raise ValueError(
                f"表达式仅允许数值常量, 拒绝 {type(node.value).__name__}: {node.value!r}")
        return repr(node.value)
    if isinstance(node, ast.BinOp):
        left, right = _translate(node.left), _translate(node.right)
        op = _BINOP.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持二元算子 {type(node.op).__name__}")
        # R22 加固: 常量幂 DoS 保护 — 纯常量 a**b 结果过大 / 指数常量超大
        if type(node.op) is ast.Pow:
            lc, rc = node.left, node.right
            if isinstance(rc, ast.Constant) and isinstance(rc.value, (int, float)) \
                    and not isinstance(rc.value, bool) and abs(rc.value) > 1000:
                raise ValueError("表达式幂指数常量过大(DoS 保护)")
            if isinstance(lc, ast.Constant) and isinstance(rc, ast.Constant) \
                    and not isinstance(rc.value, bool):
                too_big = False
                try:
                    import math as _m
                    too_big = abs(lc.value) > 1 and abs(rc.value) > 1 \
                        and abs(rc.value) * _m.log10(abs(lc.value)) > 8
                except (TypeError, ValueError, OverflowError):
                    raise ValueError("表达式常量幂无法估值")
                if too_big:
                    raise ValueError("表达式常量幂结果过大(DoS 保护)")
        return f"({left} {op} {right})"
    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持一元算子 {type(node.op).__name__}")
        return f"({op}{_translate(node.operand)})"
    raise ValueError(f"表达式含不支持的语法节点: {type(node).__name__}")


def translate_expression(expression: str) -> str:
    """白名单表达式 → 聚宽 pandas 代码行。

    先 normalize_expression(全角→半角), 再解析; 失败模式全部显式抛错:
      * 语法错误 / 白名单外算子 / 未定义变量 / 不可平移算子(slp)
    """
    expr = normalize_expression(expression)
    if not expr:
        raise ValueError("expression 为空")
    from .formula_validation import validate_formula
    validate_formula(expr)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"表达式语法错误: {e}") from e
    return _translate(tree.body)


# ---------------------------------------------------------------------------
# 表达式元信息提取(窗口/字段), 供模板参数自动推导
# ---------------------------------------------------------------------------

_WINDOW_OPS = {"delay", "ts_mean", "ts_std", "ts_delta", "corr", "ts_sum",
               "ts_max", "ts_min", "ts_quantile", "ts_count", "ema",
               "ts_rank", "idx_max", "idx_min", "wma"}


def expression_meta(expression: str) -> dict:
    """从表达式提取 {max_window, fields} —— 决定 LOOKBACK 与取数字段。

    窗口取字面量参数(第二/第三位)的最大值; 字段取实际引用的变量集合。
    """
    expr = normalize_expression(expression)
    tree = ast.parse(expr, mode="eval")
    max_window = 1
    fields: set[str] = set()

    def walk(node):
        nonlocal max_window
        if isinstance(node, ast.Call):
            fname = node.func.id if isinstance(node.func, ast.Name) else None
            if fname in _WINDOW_OPS:
                for arg in node.args[1:]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)):
                        max_window = max(max_window, int(arg.value))
            for arg in node.args:
                walk(arg)
        elif isinstance(node, ast.Name):
            if node.id in VARS:
                fields.add(node.id)
        elif isinstance(node, ast.BinOp):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, ast.UnaryOp):
            walk(node.operand)
        elif isinstance(node, ast.Expression):
            walk(node.body)

    walk(tree)
    fields.add("close")          # 基准字段恒取
    return {"max_window": max_window, "fields": sorted(fields)}


def _jq_fetch_fields(fields: list[str]) -> list[str]:
    """DSL 字段名 → get_price fields(amount→money; total_mv 不走行情接口)。"""
    return sorted({_PRICE_FIELD_MAP.get(f, f) for f in fields
                   if f != "total_mv"})


# ---------------------------------------------------------------------------
# 策略导出
# ---------------------------------------------------------------------------

def export_strategy_from_expression(expression: str, name: str = "对话因子",
                                    hypothesis: str = "",
                                    stock_list: list[str] | None = None,
                                    top_n: int = 20,
                                    benchmark: str = "000300.XSHG") -> str:
    """单个表达式 → 完整可粘贴聚宽策略代码(不落盘, 直接返回字符串)。

    供 AI 对话「生成回测代码」使用: 表达式先过 normalize + translate
    (白名单/语法校验), 失败抛 ValueError 带清晰原因。
    """
    expr = normalize_expression(expression)
    translated = translate_expression(expr)     # 校验 + 平移(失败即抛)
    specs = [{"factor_id": name or "chat_factor",
              "hypothesis": hypothesis or f"对话生成: {name}",
              "expression": expr}]
    meta = expression_meta(expr)
    max_window = max(meta["max_window"], 21)
    fields = {f for f in meta["fields"] if f in VARS} | {"close"}
    expr_lines = [
        f"    # 因子 0: {name} — {str(hypothesis or expr)[:60]}",
        f"    f0 = ({translated})",
        "    f0 = (f0 - f0.mean(axis=1)) / (f0.std(axis=1) + 1e-12)",
        "    scores = scores.add(f0.iloc[-1], fill_value=0)",
        "    n_used += 1",
    ]
    code = TEMPLATE.format(
        generated=date.today().isoformat(),
        n_factors=1, factor_ids=name or "chat_factor",
        expr_marker=expr,
        stock_list=stock_list or ["510300.XSHG"],
        top_n=top_n, max_window=max_window,
        fields_list=_jq_fetch_fields(sorted(fields)),
        expr_block="\n".join(expr_lines),
        benchmark=benchmark, strategy_name=name or "对话因子",
        suggested_start="2018-01-02", suggested_end=date.today().isoformat())
    return code


def export_strategy(pool_path: str, out_py: str,
                    stock_list: list[str] | None = None,
                    top_n: int = 20,
                    benchmark: str = "000300.XSHG",
                    strategy_name: str = "CertAlpha策略",
                    suggested_start: str = "2018-01-02",
                    suggested_end: str = "2026-08-31") -> str:
    """从幸存因子池生成完整可粘贴的聚宽策略文件, 返回落盘路径。"""
    entries = []
    p = Path(pool_path)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))
    specs = [json.loads(e["spec_json"]) for e in entries]
    factor_ids = ", ".join(s["factor_id"] for s in specs) or "(空池)"

    expr_lines: list[str] = []
    skipped: list[str] = []
    max_window = 1
    fields: set[str] = {"close"}
    for i, s in enumerate(specs):
        try:
            translated = translate_expression(s["expression"])
            meta = expression_meta(s["expression"])
        except (ValueError, SyntaxError) as e:
            skipped.append(f"{s['factor_id']}({e})")
            continue
        max_window = max(max_window, meta["max_window"])
        fields.update(meta["fields"])
        # 因子值横截面 z-score 后累加(等权合成), 避免量纲差异
        expr_lines += [
            f"    # 因子 {i}: {s['factor_id']} — {str(s.get('hypothesis', ''))[:60]}",
            f"    f{i} = ({translated})",
            f"    f{i} = (f{i} - f{i}.mean(axis=1)) / (f{i}.std(axis=1) + 1e-12)",
            f"    scores = scores.add(f{i}.iloc[-1], fill_value=0)",
            "    n_used += 1",
        ]
    expr_block = "\n".join(expr_lines) or "    pass"
    # 取数字段必须覆盖表达式引用(聚宽 field 白名单内)
    fields = {f for f in fields if f in VARS} | {"close"}
    # 表达式标记: 前端从完整代码里解析回表达式(策略库打开→可编译运行)
    marker = " ;; ".join(str(s.get("expression", "")) for s in specs if s.get("expression"))
    code = TEMPLATE.format(
        generated=date.today().isoformat(),
        n_factors=len(specs), factor_ids=factor_ids,
        expr_marker=marker or "(无)",
        stock_list=stock_list or ["510300.XSHG"],
        top_n=top_n, max_window=max(max_window, 21),
        fields_list=_jq_fetch_fields(sorted(fields)),
        expr_block=expr_block,
        benchmark=benchmark, strategy_name=strategy_name,
        suggested_start=suggested_start, suggested_end=suggested_end,
    )
    if skipped:
        code += f"\n# 跳过不可导出因子: {'; '.join(skipped)}\n"
    Path(out_py).write_text(code, encoding="utf-8")
    return out_py
