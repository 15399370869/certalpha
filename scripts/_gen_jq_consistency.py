import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# 生成 4 个因子的聚宽一致性检验策略文件(桌面交付)
# v2: 模板支持指数代码字符串池(_resolve_pool 调仓日内动态取成分), 无需字符串替换
import sys
import os

sys.path.insert(0, _ca_repo(''))
from certalpha.export_jq import (export_strategy_from_expression,
                                 translate_expression, expression_meta)

ZZ1000 = "000852.XSHG"   # 中证1000
OUT_DIR = _ca_path('CERTALPHA_USER_ROOT', r"\Desktop\certalpha_聚宽一致性检验")
os.makedirs(OUT_DIR, exist_ok=True)

factors = [
    ("B2_背离平滑10_ZZ1000",
     "rank(-ts_mean(corr(volume,close,5),10))",
     "量价背离平滑10日 | 本地 RankIC=0.03816 ICIR=0.3466"),
    ("E4_三合一复合_ZZ1000",
     "rank(-ts_mean((high-close)/(high-low+0.01),10) - ts_mean(corr(volume,close,10),10) - ts_std(close/ts_mean(close,20)-1,20))",
     "三合一复合 | 本地 RankIC=0.03726 ICIR=0.3001"),
    ("R20_背离复合_ZZ1000",
     "rank(-(close/delay(close,20)-1) - corr(volume,close,20))",
     "20日反转×量价背离 | 本地 RankIC=0.04645 ICIR=0.3700"),
    ("复合跨风格_R24x池A_v3",
     "rank(rank(ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),5)) + rank(ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),60)) + rank(rank(-ts_std(close/delay(close,1)-1,20)) + rank(-total_mv)) + rank(ts_mean(rank(-ts_delta(close,5)/ts_std(close,5)) + rank(-total_mv),5)) + rank(rank((close/ts_mean(close,5)-close/ts_mean(close,20)) - (ts_std(volume,10)/ts_mean(volume,10)))) + rank(rank(-ema(corr(volume,close,3), 10))) + rank(rank(-ts_mean(corr(volume,close,3), 20))) + rank(rank(-ema(corr(volume,close,10), 10))) + rank(rank((close/ts_mean(close,5)-close/ts_mean(close,20)) - (ts_std(volume,5)/ts_mean(volume,5)))) + rank(rank(-ema(corr(amount,close,5), 10))) + rank(rank(-(ts_std(volume,20)/ts_mean(volume,20)))))",
     "复合跨风格 R24x池A v3 | 本地 RankIC=0.06117 ICIR=0.8085 DSR=1.0 PBO=0.269"),
]

results = []
for name, expr, note in factors:
    meta = expression_meta(expr)
    try:
        # stock_list 传指数代码字符串: 模板 _resolve_pool 在调仓日内
        # get_index_stocks(动态成分, PIT 正确); 模块层绝不调 get_index_stocks
        # (context 仅存在于策略函数内, 模块级调用 = NameError)
        code = export_strategy_from_expression(
            expr, name=name, hypothesis=note,
            stock_list=ZZ1000,
            top_n=30, benchmark=ZZ1000)
        fname = os.path.join(OUT_DIR, name + ".py")
        with open(fname, "w", encoding="utf-8") as f:
            f.write(code)
        compile(code, fname, "exec")   # 语法自检
        results.append((name, fname, code.count("\n"), meta["max_window"]))
        print("OK  %-24s lines=%4d lookback=%d" % (name, code.count("\n"), meta["max_window"]))
    except Exception as e:
        results.append((name, None, 0, 0))
        print("FAIL %s: %s: %s" % (name, type(e).__name__, e))

print("\nsaved to:", OUT_DIR)
sys.exit(0 if all(r[1] for r in results) else 1)
