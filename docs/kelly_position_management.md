# 三层凯利仓位管理

实现计划 v3 根据 2026-11-04 用户消息“做这三个层级”和“接入网页配置和 HMM 训练器”实施。基线为 development 的 28379c3。交付包括截面、时序、元配置三个 Python API、JSON 命令行入口、模拟交易网页配置、HMM 训练器、成交执行适配和回归测试。隔离工作树保存本次改动，远端通过任务分支和指向 development 的 PR 交付。回退可撤回对应提交。原冻结账户有代码身份校验，更新运行代码后需按现有流程建立新合同。

## 共同输入与边界

输入为已实现、已扣成本的超额简单收益，采用统一币种、频率、持有期和资金口径。行索引表示收益已经完整可用的时刻。持有期不得重叠。外部 alpha、IC 标定、行业和子策略持仓也应在决策时可得。调用者负责这些上游数据契约，模块校验日期轴、有限值、可用时间和名称对齐。代码不能仅凭一组收益值证明数据已扣成本、标签不重叠或信号未使用未来数据。

每次计算只选 asof 及以前的最后 lookback 条观测。窗口内缺失数据会报错，样本不足时返回全现金和 INSUFFICIENT_HISTORY。输出包含配置、样本区间、样本数、收益输入摘要、决策摘要、权重、现金和诊断信息。固定窗口等参数应在实验前确定。

默认无杠杆、仅做多，fraction=0.1。资金权重是账户净值的比例，约束后余额保留为现金。因子信号加权时可以取相对比例，但必须另外保留输出的总暴露量，不能把归一化后的相对权重直接当作凯利资金仓位。

## 层级一

`allocate_cross_section` 接收个股收益或可投资因子组合收益。默认使用滚动均值估计预期超额收益，也可以传入 expected_returns 与 expected_asof。IC 输入需同时传入 ic、ic_to_return 和 expected_asof。ic_to_return 是由上游历史样本标定的每单位 IC 对应收益，各列与收益矩阵一致，输出完整保存此标定。

目标函数为 `max c * mu.T @ w - 0.5 * w.T @ Sigma @ w`，无约束解为 `c * solve(Sigma, mu)`。这是小收益条件下的二阶对数增长近似。约束直接进入优化，支持个股/因子权重上限、总暴露上限和行业/分组上限。默认 lookback=60、min_samples=30、max_weight=0.05、max_exposure=1、shrinkage=0.2。协方差先向对角阵收缩，再设最小特征值，避免奇异求逆。

```python
from certalpha.kelly import KellyConfig, allocate_cross_section

decision = allocate_cross_section(
    stock_net_excess_returns, asof=signal_date,
    config=KellyConfig(fraction=0.1, max_weight=0.05),
    expected_returns=alpha, expected_asof=alpha_available_at,
    groups=stock_industries, group_caps=industry_limits,
)
```

因子组合可用相同接口，把列名换成因子名，并显式设定合适的 max_weight。因子层数据应来自有明确持仓和成本口径的因子收益。

## 层级二

`allocate_timing` 先用滚动标准差倒数形成相对权重，再对该组合窗口内收益最大化平均 `log(1 + f*r)`，搜索范围为 0 到 1，最后乘分数凯利和可选市场状态概率。均值非正时为零仓位，零波动用 variance_floor 保护。单列输入可对一个策略做择时。

新冻结账户可显式选择 `hmm_method="pf"`。它先在截至决策日的参考收益窗口拟合原两状态 HMM，再用连续潜在波动尺度的粒子滤波计算高均值状态概率。PF 使用固定的 256 粒子、种子 17、Student-t 自由度 5 和预设的 AR(1) 波动参数；配置写入新账户合同及每日诊断。未选择时继续使用原 HMM 精确前向过滤，已有合同不被静默改写。PF 是实验性推断选择，尚无收益或仓位改善的证据；样本不足仍保持现金，滤波退化则中断而不补造概率。

默认 lookback=10、min_samples=10、max_weight=1。trend_probability 可传入趋势状态过滤概率，regime_asof 必须不晚于决策时刻。该接口使用概率线性缩放暴露。`filtered_trend_probability` 在已完成的净收益上拟合两状态高斯 HMM，输出高均值状态在最后一个已观测日的过滤概率。每个决策日独立在截至该日的窗口内训练，训练不足 20 条时返回零概率和全现金。全样本平滑后验会引入未来信息，不满足输入契约。输出包括波动率配比、原始凯利、实际目标暴露、胜率与盈亏比。

```python
from certalpha.kelly import allocate_timing

timing = allocate_timing(
    strategy_net_excess_returns, asof=signal_date,
    trend_probability=filtered_trend_probability,
    regime_asof=regime_available_at,
)
```

10 期是初始工程配置。用户提供的“10 日在 A 股短期动量中优于 30 日”缺少区间、股票池、成本、样本量和代码/数据版本，实验条件待补全。此处没有据此认定某个窗口普遍更好。

## 层级三

`allocate_meta` 使用子策略净超额收益的均值和协方差配置总资金，默认单策略上限 35%。可同时提供 strategy_holdings 与 holdings_asof，把子账户净值权重穿透到股票。重叠股票先合并，再应用 stock_cap 和 industry_caps，超额部分转入现金。输出同时保留子策略资金预算 weights 和最终股票 execution_weights，后者及 execution_cash_weight 供执行使用。

```python
from certalpha.kelly import allocate_meta

meta = allocate_meta(
    strategy_net_excess_returns, asof=signal_date,
    strategy_holdings=current_strategy_holdings,
    holdings_asof=holdings_available_at, stock_cap=0.05,
    industries=stock_industries, industry_caps=industry_limits,
)
```

三个层级可各自使用。若组合使用，子策略持仓可包含其时序缩放后的现金比例，然后由元配置穿透。此时折扣会按配置叠乘，应在合同中明确总风险预算。收益估计应使用持续观察的参考策略账本，以便实际账户空仓时仍能积累策略样本。

## 命令行与执行

```text
python -m scripts.kelly_allocate request.json result.json
```

request 包含 layer（cross_section、timing 或 meta）、asof、可选 config 及该层 API 的其他参数。returns 包含 available_at 日期数组、columns 名称数组和 values 二维收益数组。输出文件采用排他创建，已有结果会拒绝覆盖。

```json
{
  "layer": "timing",
  "asof": "2026-01-06",
  "config": {"lookback": 3, "min_samples": 3},
  "returns": {
    "available_at": ["2026-01-02", "2026-01-05", "2026-01-06"],
    "columns": ["momentum", "value"],
    "values": [[0.01, 0.002], [-0.005, 0.003], [0.006, -0.001]]
  }
}
```

上例是语法示例。股票层决策或已穿透的元配置可通过 `run_kelly_execution(scores, panel, decisions=decisions, corporate_actions=actions, ...)` 进入已有成交引擎。decisions 必须覆盖每个调仓日，股票代码采用引擎规范的六位代码，asof 与对应日线信号日期一致。日线模式把日期视为收盘时点。缺失日期、摘要损坏及正权重股票不在可交易信号集合中都会拒绝执行。

引擎使用显式 allow_cash_allocation 允许现金余额，并把它绑定到 allocation_identity 和协议摘要。目标仓位为零时仍生成减仓订单。停牌、涨跌停、手数和费用可能使实际持仓偏离目标上限，实际账本记录成交结果。

模拟交易网页的「新建冻结策略」支持选择 Top-K 等权或分数凯利，可设置凯利折扣、滚动日数、最低样本、总仓位和单票上限，并可启用 HMM 与其训练窗口。凯利账户使用相同因子的等权参考账本逐日估算已实现净收益，HMM 和凯利决策都只读取截至该信号日的参考收益。账户合同冻结所有配置，每日事件保留最新仓位决策和 HMM 诊断。账户页面显示目标现金和状态概率。网页当前只接入第二层总仓位，因子/个股矩阵和多子策略资金配比继续通过 Python 与 CLI 提供。

验收使用工程夹具验证公式、边界、网页配置合同和成交路径。真实 CSMAR 收益、三层联合回测和参数收益评估尚未执行。

理论依据为 J. L. Kelly Jr. (1956), A New Interpretation of Information Rate, Bell System Technical Journal, 35, 917–926，DOI 10.1002/j.1538-7305.1956.tb03809.x。矩阵二阶近似与本版本的收缩、约束和默认值是显式实现选择。
