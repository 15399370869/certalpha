# Point-in-Time 数据层（v1）

## 唯一业务入口

```python
from certalpha.pit_data import get_panel

pit = get_panel(
    fields=["close", "amount", "universe_member", "is_suspended",
            "is_st", "is_one_price_limit_up", "industry", "net_profit"],
    universe="zz1000",
    start="2019-01-01",
    end="2023-08-31",
    asof_rule="before_open",
    adjustment="wind_total_return",
    availability_lag=0,
)
close = pit.field("close")
```

`before_open` 会把收盘后或“只有公告日期、没有公告时刻”的字段自动滞后一
交易日；`after_close` 和 `next_open` 表示在 t 日收盘后形成信号供下一交易环节使用。
额外的 `availability_lag` 只能是非负交易日数。

## 已统一的时点对象

- 历史指数成分：`IDX_Samples` 纳入/调出事件逐日回放；A500 发布日前不倒填。
- 上市/退市：`AF_Co.Listdt` 与 `SPT_LTDSTACHG.Execudt`。
- 停牌：`LIQ_SUSPENSION` 区分全日与非全日。
- ST/*ST：使用 `STK_MKT_DALYR` 每日历史简称，不用当前简称倒灌。
- 涨跌停/一字板：来自 `TRD_Dalyr.LimitStatus` 与当日最高最低价。
- 财务：首披按实际披露日生效；更正从自身更正公告日起生效；修订前后版本共存。
- 行业：固定分类体系，按 `ImplementDate <= t` 的最近记录取值。
- 复权：只接受显式 `raw`、`wind_total_return`、`wind_price_return`，并登记
  复权因子来源及 Wind 数据锚。
- 交易日历：来自请求区间 `TRD_Dalyr` 实际交易日并计算版本哈希。
- 血缘：每个字段登记原始表/列、清洗规则、可得阶段、实际滞后和源清单锚。

## 旁路禁令

正式业务入口不得直接读取 `data_wind`、`panel_train`、`panel_test`、
`exp_data` 或旧 `akshare_cache` 的 parquet。物理读盘只允许出现在数据适配器；
`certalpha.data_access_guard` 在测试/CI 中扫描正式工作台入口，违规即失败。模型预测、
OOF 和证书等实验产物不属于市场数据，可继续按各自工件合同读取。

历史 retired_source 冻结证据中的 `retired_source_ml.py`、`retired_source_nested.py` 仍按旧数据合同读取已封存
面板，其源码 SHA 已绑定历史证据，不能原地改写后冒充原实验。它们是只读历史例外，
不允许用于新 PIT 研究；下一证据 era 应以新 run-id 重放并迁移，而不是覆盖旧证据。

## 当前诚实边界

1. 公告表只有日期没有日内时刻，因此盘前口径保守滞后一交易日。
2. 现有上市主档只能可靠构造“首次上市日至最早终止上市事件”；复杂二次上市、
   恢复上市区间尚未由当前表完整证明，查询元数据会登记这一限制。
3. 日频 `is_tradable` 是严格诊断字段，不替代逐笔/盘口级成交模拟。
4. 新字段必须先加入字段契约与合成测试；未登记字段直接拒绝，不能静默进入研究。

