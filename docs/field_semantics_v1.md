# 字段语义表 v1（冻结稿）— D2 基本面链的预注册口径

> 地位：本表是 **TTM / 修订事件流 / 分类 TTL** 实现与测试的唯一口径（用户贴文《项目全面优化结论》
> §三 + §P1 任务 1"冻结字段语义表"，2026-10-06 裁定）。任何字段语义变更必须版本化并落裁定台账，
> 禁止在代码里静默改口径。
>
> 关系接口：字段**挂载/可生成**事实源仍是 `certalpha/factor_contract.py`（DATA_SOURCE_FIELDS /
> generatable_fields / capability_hash）；本表只定义每个字段**是什么、怎么算、多久算旧、PIT 怎么取**。
> 波 2 实现为 `certalpha/field_semantics.py` 的 `FIELD_SEMANTICS`，由 factor_contract 导出展示。

## 1. 语义三分类（value_semantics）

| 分类 | 定义 | 聚合规则 | 例 |
|---|---|---|---|
| `stock`（时点存量） | 资产负债表类，某一时点的余额 | **不滚动求和**；取截至当日最近已披露值 | 总资产、净资产、存货、现金 |
| `flow`（区间流量） | 利润表/现金流量表类，一段期间的累计发生 | 单季还原后 **4 季滚动求和 = TTM** | 营业收入、净利润、经营现金流 |
| `ratio`（比率/估值） | 由上述两类派生 | **优先由底层 TTM 分子分母重算**，禁止直接对历史比率做滚动平均 | ROE、毛利率、PB、PE-TTM |

## 2. TTM 冻结公式（贴文 §3.1 原式）

单季还原（累计型 YTD 差分）：

```
X_single(Q1) = X_YTD(Q1)
X_single(Q2) = X_YTD(H1) − X_YTD(Q1)
X_single(Q3) = X_YTD(9M) − X_YTD(H1)
X_single(Q4) = X_YTD(FY) − X_YTD(9M)
X_TTM(t)     = Σ_{j=0..3} X_single(t−j)
```

- 资产负债表（stock）：不求和，取当日已披露最新值。
- ROE_TTM 冻结为 `NetProfit_TTM / ((Equity_t + Equity_{t−4Q}) / 2)`；历史净资产不足时
  **返回缺失**，或走**显式标注的降级指标**（用期末净资产），**禁止未标注的静默切换**。
- 现状差距（诚实）：`wind_loader.py` 当前为季频年化近似（Q1×4 / H1×2 / Q3×4÷3 / FY×1），
  隐含"剩余季度与已发生季度节奏相同"的季节性偏误——**只能作早期近似，不是正式 TTM**
  （贴文 §3.1 判定，波 2 替换）。

## 3. PIT 取值规则（贴文 §3.2 事件流）

- 以 **announce_date / effective_date（披露日或市场可得日）** 为 as-of 键，**不是报告期末日**
  （否则前视泄漏）。
- 版本链：同一 `report_period` 允许多版本 V1→V2→V3（更正公告），每个交易日取
  **截至当日的最近有效版本**（把现状"按日期取最近值"升级为"按日期取最近有效版本"）。
- 每个值携带：`report_period, announce_date, effective_date, revision_date, revision_version,
  source_table, source_column, value_semantics, aggregation, unit, currency, staleness_days`。
- 验收铁律：任意交易日不得读取未来披露的报表；同一输入重算结果逐位稳定。

## 4. 分类 TTL（贴文 §3.3 表；evidence 层映射见裁定台账 §5.1）

| 数据类型 | TTL | 前端状态 |
|---|---|---|
| 日行情、成交量、成交额 | 当日 | 新鲜 / 隔日陈旧 |
| 分析师预测、评级、研报计数 | 90 自然日（可配置） | 89 valid / 90 warn / 91 过期 |
| 季报财务值（flow/stock） | 持续到下一份财报**法定披露截止日 + 15 天**（Q1/FY：4-30、H1：8-31、Q3：10-31，各 +15） | 过期=提示"可能未更新"，不删数据 |
| 比率/估值 | 跟随其财务端分母的最严 TTL；市值端每日 | 同上 |
| 总市值/流通市值/股本 | 每日或公司行为事件驱动 | 当日 |
| 行业分类 | 持续到正式切换日 | 切换日必须 PIT 生效 |

证据对象（知识卡片/数据来源/字段映射）90 天、文献笔记豁免——见台账 §5.1 裁定。

## 5. 字段语义清单（按能力合同实测清单冻结）

### 5.1 static / demo 源（挂载 35，可生成 35；demo 同 static）

| 类别 | 字段（35 可生成） | 说明 |
|---|---|---|
| flow | `revenue` `net_profit` `ocf` `op_cost` | 现值=年化近似，波 2 换 TTM |
| ratio | `roe` `debt_ratio` `gross_margin` `bps` `pb` `pcf` `pe_ttm` `pe_static` `ps` `peg` | 由底层重算；pe_static 用上年 EPS 属显式标注口径 |
| 价量 | `close` `high` `low` `open` `volume` `amount` | 当日 |
| 市值 | `total_mv` `float_mv` | 每日 |
| 事件 | `rating_num` `rpt_cnt_3m` | TTL 90 天档 |
| 供应商财务字段 | `adj_net_profit` `asset_turnover` `cfps` `debt_equity` `equity_multiplier` `net_margin` `np_growth` `ocf_to_np` `rev_growth` `roa` `roe_adj` | 直接读取静态供应商字段，支持算子编译 |

### 5.2 CSMAR 源（挂载 35 = 价量 6 + 财务原生 24 + 派生 5；可生成 35）

| 类别 | 字段 | 数 |
|---|---|---|
| 价量（当日） | `close` `high` `low` `open` `volume` `amount` | 6 |
| stock 存量 | `total_assets` `total_liab` `equity` `equity_parent` `minority_eq` `cash` `receiv` `inventory` `goodwill` `intangible` `defer_tax_ast` `lease_liab` `long_loan` `short_loan` `right_assets` `shares` `contract_liab` | 17 |
| flow 流量 | `revenue` `net_profit` `ocf` `op_cost` `income_tax` `rd_exp` `capex` | 7 |
| ratio 派生 | `roe` `debt_ratio` `gross_margin` `bps` `roa` | 5 |

无 `pe_ttm` 等估值类（此 CSMAR 合同无估值表）——合同如实拒绝，不伪造。

CSMAR 的 ROA 分子取合并利润表净利润（FS_Comins.B002000000）还原单季后合计四季。分母取同一报告期及上年同季的合并资产总额（FS_Combas.A001000000）均值。所有分量按版本链取截至评价日已披露值，使用原有首披和更正公告日规则。分量缺失、季数不足或资产非正时返回缺失。收盘可使用当日公告，盘前按 PIT 接口滞后一交易日。静态源的同名字段沿用供应商口径。

## 6. 预注册验收用例（贴文 P1 必测清单 → 归属与判据）

| # | 用例 | 归属 | 判据 |
|---|---|---|---|
| 1 | 披露前不可见 | D2 | T 日读不到 announce_date>T 的任何版本 |
| 2 | 披露日可见 | D2 | T=announce_date 当日可读 V1 |
| 3 | 披露次日规则 | D2 | T+1 仍读 V1（无新公告不变） |
| 4 | Q1/H1/Q3/FY 单季还原 | D2 | 合成 YTD 序列差分还原逐季值逐位相等 |
| 5 | 跨年 TTM | D2 | FY 与次年 Q1 组合的 4 季窗口正确滚动 |
| 6 | 财报更正（V1→V2） | D2 | 修订日前读 V1、修订日起读 V2，边界日不漂移 |
| 7 | 修订前后取值变化 | D2 | 同报告期两版本值不同且各自时间段可复现 |
| 8 | 89/90/91 天边界 | D2（evidence_ttl） | 89 valid / 90 warn / 91 拦 confirm |
| 9 | 行业切换日 | D3 | 切换日之前用旧行业、之后用新行业（PIT 生效） |
| 10 | 缺失市值 | D3 | fail-closed 或显式降级标记，不静默 |
| 11 | 小行业 | D3 | 行业内股票数 < 最少样本数时按冻结规则处理并记诊断 |
| 12 | 病态回归矩阵 | D3 | 条件数超阈 → fail-closed 或显式降级+原因 |

## 7. 坑（实现时逐条防）

1. 年化近似不是 TTM（季节性偏误：建筑/消费/旅游/券商季度分布不均）。
2. 更正记录不能"永久丢弃"（现状偏保守：筛掉更正状态只留首披 → 修订后长期用旧值，波 2 改事件流）。
3. 比率禁止对历史比率值滚动平均（必须分子分母各自 TTM 后相除）。
4. as-of 键用披露日，绝不用报告期末日。
5. 缺失降级必须显式标注，不许静默切换分母。
6. 单位/币种随字段携带（元/万元、CNY/HKD/USD），跨单位混算直接拒绝。
7. 字段准入按数据源合同核对；字段已准入时，样本内仍可能因覆盖不足而缺失。
