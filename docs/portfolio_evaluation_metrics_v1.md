# 组合评价指标 v1（2026-10-27）

分析版本 `portfolio-analytics/1.0.0`，响应 schema `certalpha.portfolio-evaluation/v1`。默认 252 会话/年、无风险年利率 0、下行年目标 0、历史尾部置信度 95%。完整 policy 与 policy_hash 随 JSON 导出。它是新增描述性分析口径，现有执行协议及正式验收阈值不变。旧冻结报告不回写。

## 使用位置

8600 工作台的回测进程、历史结果展开报告和任务详情中都有“组合评价指标”，包含收益、风险、风险调整、交易与成本、稳健性五组，可导出完整指标 JSON。旧任务有完整且可对账的成交账本时可只读补算；没有账本、中止前缀或账本对账失败时，不从历史描述性曲线补数。

API：`GET /api/workspace/runs/{runId}/evaluation`；`?format=json` 下载。无数据返回条件不足；指纹、现金/持仓对账或日期匹配失败返回 422。接口计算不修改原 report_snapshot.json，不消耗回测或确证名额。

## 指标定义

| 组别 | 指标及约定 |
|---|---|
| 收益 | 累计净收益=末值/初值−1；CAGR 使用实际自然年跨度 ACT/365.2425；超额收益=策略累计收益−基准累计收益，单位为百分点；相对收益=策略增长倍数/基准增长倍数−1 |
| 风险 | 最大回撤包含期初净值，输出正的跌幅；波动率使用日净收益样本标准差 ddof=1；下行波动为全部日期上 min(r−日目标,0) 的均方根，不能只在亏损日上计算标准差 |
| 尾部 | VaR 是负的历史收益经验下分位数（inverse empirical CDF），不是最大可能损失；ES 对最差 5% 的概率质量取均值，边界观察按小数权重分配。95% 时尾部不足约 5 个观察会标 limited。若尾部收益也盈利，损失读数可以为负，不强制改零 |
| 比率 | Sharpe=平均日超无风险收益/日收益样本标准差×√252，年利率按复利转日率；Sortino 使用平均超目标日收益与下行均方根；Calmar=自然年 CAGR/最大回撤幅度；IR 使用日主动收益均值/其样本标准差×√252，跟踪误差为后者×√252 |
| 胜负 | 区分资金日胜率、平均盈利日/亏损日比、资金日利润因子；以及每只证券从空仓到再次空仓的回合胜率、平均盈利回合金额/亏损回合金额、回合利润因子。回合包含费用、分红、拆股和退市核销；部分卖出仍属同一回合，未结束持仓不能算已实现盈利 |
| 换手 | 新读数=Σ当日买卖绝对成交参考金额/各日调仓前净资产；年化=总换手/资金日数×252。旧协议按初始资金计换手并列，名称明确区分，两者不互相覆盖 |
| 执行 | 滑点、冲击、未成交权重、买卖受阻、延迟与部分成交来自执行账本；滑点/冲击已进入成交价，不再次从净收益扣除 |

零波动、零下行风险、零回撤或无亏损导致比率分母为零时返回 null / insufficient，不制造 0 或无穷大评级。短窗口 CAGR 可能极大，不能解释为未来每年能达到。页面不按“Sharpe>2 优秀”等固定阈值贴标签。

## 基准输入

基准通过报告的 `evaluation_inputs.benchmark` 提供，要求名称、来源、回报类型与逐日序列。与组合日收益日期必须逐一相同，禁止删日、补零、向前填充或自动裁剪。全池等权曲线不自动当作沪深300。价格指数与策略含分红收益并列时会提示口径差异。

```json
{
  "name": "经核验的基准名称",
  "source": "数据源与版本/文件标识",
  "return_basis": "total_return",
  "returns": [{"date": "2024-01-03", "return": 0.001}]
}
```

该示例不包含完整区间，不能直接用于实际评价。实际需提供账本全部日期。`return_basis=price_return` 会触发价格指数差异提示。

## 稳健性与显著性

单次回测不能证明 OOS 或参数稳健。可给 `evaluation_inputs` 附加：

- `in_sample_portfolio`：另一份完整执行结果；与本次账本执行/成本口径相同且窗口不重叠时计算 `1−OOS Sharpe/IS Sharpe`，仅在 IS Sharpe>0 时定义。
- `parameter_cases` / `walk_forward_folds`：对象含 `expected_case_ids` 和 `cases`。每个 case 含 case_id、status、portfolio；Walk-Forward 另需 train_end、model_sha256，且时序必须合格。至少三项、完整预定清单全部完成才报告最差净收益；失败/未执行案例保留。日期分割、字符串模型绑定与这些聚合本身不能证明样本独立性、完整 purge/embargo 或模型训练无前视。
- `cost_stress`：base/high/stress 三份实际执行结果。校验相同信号、面板、股票池、日期和非成本规则，成本参数逐级不下降；成本、协议和账本指纹均须不同。base 必须等于当前主账本。输出三组净收益、总成本及压力减基准的百分点变化。

净日收益统计复用既有 Newey-West/Bartlett HAC 均值估计及区块 Bootstrap；日收益 horizon=1，不误用 h 日标签重叠长度。不按未经选择校正的 p 值自动放行，独立确证始终另行验收。普通单样本 t 检验要求独立观察，不能直接把这个前提当作交易日收益已满足，参见 [SciPy 的 ttest_1samp 定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html)。收益、交易和风险指标的定义边界也可参照 [QuantConnect 官方统计接口](https://www.quantconnect.com/docs/v2/cloud-platform/api-reference/backtest-management/read-backtest/backtest-statistics)。

## 复跑和导出

```cmd
.venv\Scripts\python.exe scripts\evaluate_portfolio_metrics.py --snapshot 原报告.json --out 不存在的新目录
.venv\Scripts\python.exe scripts\evaluate_portfolio_metrics.py --snapshot 原报告.json --benchmark-json 基准.json --out 不存在的新目录
.venv\Scripts\python.exe scripts\run_portfolio_cost_stress.py --inputs 输入清单.json --out 不存在的新目录
```

成本输入清单含 scope=exploratory、base_protocol_ref、scores/panel/corporate_actions 三个 `{path,sha256}` 条目，以及 execution 的 top_n/rebalance_days/capital_cny/participation_rate。路径相对输入清单解析。原始行情应先经 PIT 层生成、绑定为这份显式输入；压力工具不自行抓取或切换股票池。运行前落盘计划与独立场景注册表，不修改主注册表。偏高/压力分别把佣金、最低费、价差、残余滑点、冲击系数和上限乘 1.5 / 2，法定印花税不变。三个场景真实重跑成交与现金约束，不以净收益减倍数费用替代。

## 本次验证证据

- `certalpha_runs/portfolio_metrics_20261027/tests.xml`：6 个相关测试文件、93 个用例通过；非全仓认证。
- `development_v2/evaluation.json`：对旧冻结开发区账本只读补算，附输入/代码绑定计划。
- `cost_stress_v2/`：通过 PIT 层重新取得 2023-04-21 至 2023-07-24 的 30 只股票、4 个既有冻结信号日，三组实际执行均完成。基准/偏高/压力累计净收益分别 17.507343% / 17.313603% / 17.128433%，成本占初始资金约 53.1337 / 70.8277 / 88.7847 bps，压力较基准下降 0.378910 个百分点。
- 网页另用已有运行 `ws_20261027_133928_45b5e4` 验收：2022-01-11 至 2023-08-31、398 个资金日，累计净收益约 −33.21%，最大回撤约 34.74%。这说明预筛晋级不能替代扣成本收益验证。该运行未绑定基准，相关指标正确显示条件不足。

两个案例的数据、模型和区间不同，不能混成一个效果结论。本轮没有执行封存评价或证明独立盈利。浏览器已检查 1280 桌面和 390 窄屏；修复了历史宽表滚动时展开指标被裁切的问题。
