import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# 预取架构端到端模拟: 仿聚宽引擎生命周期 exec 策略文件,
# initialize(预取) → 逐日 execute(切片打分) → 断言无 get_price 日调用 + 因子可产出
import sys
import types
import numpy as np
import pandas as pd

sys.path.insert(0, _ca_repo(''))

results = []

def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

# ---- 合成"聚宽数据源": 60 只股票 × 2018-2026 日线 ----
rng = np.random.default_rng(3)
all_dates = pd.bdate_range("2017-12-01", "2026-08-31")
codes = [f"{str(i).zfill(6)}.XSHE" for i in range(1, 61)]
n = len(all_dates)
misprice = np.zeros((n, len(codes)))
for t in range(1, n):
    misprice[t] = 0.5 * misprice[t - 1] + rng.normal(0, 0.012, len(codes))
ret = misprice * 0.5 + rng.normal(0.0003, 0.015, (n, len(codes)))
price = pd.DataFrame(100 * np.cumprod(1 + ret, axis=0), index=all_dates, columns=codes)
volume = pd.DataFrame(np.abs(rng.normal(1e6, 3e5, (n, len(codes)))), index=all_dates, columns=codes)
money = volume * price

class _JQData:
    """模拟聚宽数据网关: 统计 get_price 调用次数(必须=股票池批次数, 即 1~2 次)。"""
    def __init__(self):
        self.n_price_calls = 0
        self.n_fundamentals_calls = 0

    def get_price(self, stocks, start_date=None, end_date=None, count=None,
                  frequency="daily", fields=("close",), panel=False):
        self.n_price_calls += 1
        out = {}
        for f in fields:
            df = {"close": price, "volume": volume, "money": money}.get(f)
            if df is None:
                continue
            sub = df[stocks]
            if start_date is not None:          # 区间取数(预取路径)
                sub = sub.loc[start_date:end_date]
            if count is not None:               # count 取数(旧逐日路径, 不应出现)
                sub = sub.tail(count)
            out[f] = sub
        # 单字段 → 宽表(单层); 多字段 → 长表风格不给 code 列, 模拟 MultiIndex
        if len(out) == 1:
            return list(out.values())[0]
        mi = pd.concat(out.values(), axis=1, keys=out.keys())
        mi.columns = pd.MultiIndex.from_tuples(
            [(f, c) for f in out for c in out[f].columns])
        return mi.sort_index(axis=1)

    def get_fundamentals(self, q, date=None):
        self.n_fundamentals_calls += 1
        cap = pd.DataFrame({"code": codes,
                            "market_cap": rng.uniform(50, 2000, len(codes))})
        return cap

    def get_index_stocks(self, idx, date=None):
        return codes

    @staticmethod
    def query(*a, **k):                       # 支持 .filter(...).in_() 链
        class _Q:
            def filter(self, *a, **k):
                return self
        return _Q()

DQ = _JQData()
jq = types.ModuleType("jqdata")
jq.get_price = DQ.get_price
jq.get_fundamentals = DQ.get_fundamentals
jq.get_index_stocks = DQ.get_index_stocks
jq.order_target_value = lambda s, v: None
jq.valuation = types.SimpleNamespace(code="code", market_cap="market_cap")
jq.query = DQ.query
sys.modules["jqdata"] = jq

class _Log:
    def __init__(self):
        self.lines = []
    def info(self, *a, **k): self.lines.append(str(a))
    def warn(self, *a, **k): self.lines.append("WARN " + str(a))
    def error(self, *a, **k): self.lines.append("ERR " + str(a))
    def debug(self, *a, **k): pass

class _RunParams:
    start_date = pd.Timestamp("2018-01-02")
    end_date = pd.Timestamp("2026-08-31")

class _Ctx:
    def __init__(self):
        self.run_params = _RunParams()
        self.previous_date = None
        self.portfolio = types.SimpleNamespace(total_value=1e6, positions={})

log = _Log()
ns = {"log": log, "OrderCost": lambda **k: None,
      "set_benchmark": lambda *a: None, "set_option": lambda *a, **k: None,
      "set_order_cost": lambda *a, **k: None, "run_daily": lambda *a, **k: None,
      "get_current_data": lambda: {}, "attribute_history": lambda *a, **k: None,
      "get_price": DQ.get_price, "get_fundamentals": DQ.get_fundamentals,
      "get_index_stocks": DQ.get_index_stocks}
g = types.SimpleNamespace()
ns["g"] = g

code = open(_ca_path('CERTALPHA_USER_ROOT', r"/Desktop/certalpha_聚宽一致性检验/复合跨风格_R24x池A_v3.py"),
            encoding="utf-8").read()
exec(compile(code, "strategy.py", "exec"), ns)

# ---- initialize: 预取发生 ----
ctx = _Ctx()
ns["initialize"](ctx)
check("initialize 后 g.panels 存在", hasattr(g, "panels") and "close" in g.panels)
check("get_price 调用次数 = 批次数(1)", DQ.n_price_calls == 1)   # 60 只 < BATCH_SIZE 100
check("get_fundamentals 只在 initialize 调 1 次", DQ.n_fundamentals_calls == 1)
check("预取面板覆盖全回测期", g.panels["close"].index[0] <= pd.Timestamp("2018-01-02")
      and g.panels["close"].index[-1] >= pd.Timestamp("2026-08-20"))

# ---- 逐日 execute: 只切片, 零请求 ----
calls_before = DQ.n_price_calls
dates = g.panels["close"].index
backtest_dates = [d for d in dates if d >= pd.Timestamp("2019-01-02")][:120]
scores_sample = None
for d in backtest_dates:
    prev = dates[dates.get_loc(d) - 1]
    ctx.previous_date = prev
    ns["execute"](ctx)
check("120 个调仓日 get_price 调用 0 新增", DQ.n_price_calls == calls_before)
check("120 个调仓日 get_fundamentals 0 新增", DQ.n_fundamentals_calls == 1)
err_lines = [l for l in log.lines if l.startswith("ERR")]
check("无调仓崩溃", len(err_lines) == 0)

# ---- 切片纪律: 无未来数据 ----
ctx.previous_date = backtest_dates[50]
p = ns["_slice_panels"](ctx.previous_date)
check("切片不越 previous_date", p["close"].index[-1] <= ctx.previous_date)
check("切片窗口宽度 = LOOKBACK+5", len(p["close"]) <= 65)

n_ok = sum(1 for _, ok in results if ok)
print("\n== 汇总: %d / %d ==" % (n_ok, len(results)))
sys.exit(0 if n_ok == len(results) else 1)
