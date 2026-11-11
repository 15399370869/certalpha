# 多因子组合研究与成交执行

入口：`python -m scripts.run_multifactor_portfolio --manifest <manifest.json> --output <新的目录>`。
固定配对、消融及参数邻域：`python -m scripts.run_multifactor_portfolio --family <family.json> --output <新的目录>`。

本功能提供 Python API 和命令行入口，尚未新增网页配置页。所有结果属于探索研究，不会修改因子证书、正式入池状态或已认证最佳结果。滚动训练后的评价区间不等于未查看过的孤立确证样本。

## 顺序与否决条件

1. 冻结输入文件摘要、完整代码摘要、运行环境、股票池、数据版本、成本协议、标签及组合参数。输出目录不可复用。
2. 通过既有双轨登记入口，消耗 `hyp_id` 的一次探索预算，并追加全局 trial 事件。技术失败也保留该次尝试；修改参数再运行需要新目录和新预算。
3. 从明确指定的 `pool.jsonl` 读取因子。检查 FactorSpec、passed 状态、前视标记、冻结合同引用、历史确证入口、成功发布结果与表达式绑定。保留原证据的范围，不把旧证书升级为新组合的证书。
4. 按清单中的固定经济优先级逐个处理：每日截面秩标准化，训练期 Gram–Schmidt 正交化，检查剩余相关性、残差 RankIC、矩阵条件数和衰减规则。不能根据此次评价收益重新安排因子顺序。
5. 只使用已经到期且经过 embargo 的标签重估权重，支持 equal、icir、risk_parity。原始相关超过阈值的因子必须经正交化消除冗余；残差无信号、仍高相关或完全重复时不保留。
6. 因子数量、权重上限、权重变化上限发生冲突时直接失败。例如停用一个大权重因子可能与变化上限冲突，不会偷偷放宽任何一项。
7. 股票优化器读取真实持仓和现金，以综合分数为 Alpha 代理，求解风险与交易摩擦惩罚下的目标权重。执行层直接使用这些权重，不再将其改成 Top-N 等权。
8. 使用原成交引擎处理手数、现金、停牌、价格限制、参与率、费用和公司行动，输出同一批真实模拟成交的 gross/net 账本。逐日复核实际持仓风险；越界保留告警并否决研究就绪状态。

## 参数与单位

- 示例采用至少 5、最多 30 个因子。阈值是可修改但必须事先冻结的实验参数，不是行业通用认证标准。
- 因子相关性：训练日每日截面相关绝对值的均值。条件数针对合并训练样本的正交残差矩阵。
- `max_factor_weight` 和 `max_factor_change` 约束正交分量。结果同时输出 `effective_original_loadings`，避免把正交分量权重当作原始因子暴露。
- 风险平价基于正交分量的历史信号收益代理协方差；报告约束后的风险贡献。权重上限可能使风险贡献不再完全相等。
- 衰减规则：最近 `decay_periods` 个已到期日 IC 全部小于 `decay_ic` 时停用；下一次固定调仓重新评估。
- `tracking_error` 是年化小数，股票协方差从决策时点之前的历史收益计算，按 `annualization` 年化并按冻结参数收缩。缺少一只证券的所需历史就报错，不做成对删除或补零。
- `industry_deviation` 是相对基准行业权重差；风格文件应为已有来源证明的、按协议统一单位的 PIT 暴露，例如标准差单位。系统不会把普通市值数值自动当成标准化暴露。
- 股票总权重为 1，禁止做空。`max_weight` 是绝对上限，`max_active_weight` 是相对基准上限。默认 1.5% 绝对上限至少需要 67 只可配置证券，否则无解。
- 换手定义为含现金一侧的半 L1：`(Σ|新股票权重−实际股票权重| + |新现金权重−实际现金权重|)/2`。因此从全现金建立满仓组合的换手是 100%。`initial_turnover` 与后续 `turnover` 分开冻结，默认分别为 1 和 0.3。
- `alpha_scale` 把综合分数映射成与年化风险项配合的年度 Alpha 代理；它不是已校准的预期收益。默认值和风险厌恶参数都需要配对实验验证。
- 约束使用 SLSQP，包含线性权重/暴露/换手约束及二次跟踪误差约束。求解成功后再次计算约束余量。不可行或数值校验失败均报错，不使用等权回退。

## 输入清单

以 `examples/multifactor_manifest.example.json` 为模板。所有相对路径相对于清单文件。

| 输入 | 格式与要求 |
| --- | --- |
| panel | Parquet，行是日期，列是 MultiIndex(field, code)，满足原执行器 PIT 字段要求及所有因子公式引用字段 |
| labels | Parquet，与行情日期及证券轴严格一致；对应冻结 horizon、信号形成和交易时点的收益标签；最后 horizon 日可未到期 |
| calendar | JSON 日期数组，覆盖整个输入区间的来源交易日历；必须与行情、标签完全一致，不能由缺日后的行情反推 |
| benchmark | Parquet，每日 PIT 基准成分权重，证券轴完整，非成员权重为 0，每日和为 1 |
| industries | Parquet，同轴每日 PIT 行业标签，不允许空值 |
| style:名称 | 每项一个同轴 Parquet 数值暴露表，至少一项；来源与单位在 scope 中记录 |
| pool | 现有 FactorPool JSONL，含 spec_json 及历史合同引用 |
| registry | 原生执行器 evaluation_protocol_registry JSON |
| actions | 已查询过的公司行动 JSON；确认为空时显式写 []；不允许用缺失文件表示无公司行动 |

`hyp_registry` 为探索预算与历史确证合同的追加式双轨注册表。它会随运行追加事件，所以不作为只读行情文件冻结；每次运行单独保存预算回执。输入标签的经济定义及 PIT 来源仍须由数据提供者保证，文件摘要只证明字节一致，不能证明数据本身真实。

因子在完整 panel 上计算，以提供公式预热历史；`feature_start` 是事先指定的有效因子历史起点。从该日起任何池内缺值直接中断，不能自动寻找一个表现更好的起点。`start` 为组合评价/建仓起点；之前必须提供足够的训练期和标签到期隔离。行情完整性覆盖整个输入期。当前风险模型要求冻结证券列表完整的历史收益，不适用缺少新股历史或非现金待结算权益的运行；这些情况明确报错。

## 配对、消融及参数邻域

family.json 示例：

```json
{
  "cases": {
    "baseline": "baseline.json",
    "candidate": "candidate.json",
    "ablation_factor_a": "without_factor_a.json",
    "ablation_factor_b": "without_factor_b.json",
    "neighbor_risk_low": "risk_low.json",
    "neighbor_risk_high": "risk_high.json"
  },
  "max_rank_ic_drop": 0.01,
  "max_net_return_drop": 0.02
}
```

candidate 必须在固定 baseline 上增加因子，模型、成本、区间及全部输入文件字节保持一致。消融每次只移除一个新增因子；批量加入多个因子而缺少逐项消融，会标为证据不足。邻域案例每次只改变风险厌恶、换手、行业偏离、跟踪误差或因子权重上限中的一项。每个已扫描参数必须同时有小于和大于中心值的案例；只有单侧案例会被标为证据不足。程序不会根据结果自动扩充扫描范围。

报告包括配对 RankIC、净收益、回撤、实际成交换手差异、各时间窗口 RankIC 增量及运行耗时差异。耗时包含 IO 和编译，不能直接作为稳定的复杂度基准。参数邻域指标差的绝对值超过事先阈值时记录断崖风险。案例失败、净收益不为正、实际敞口越界、增量不稳定、缺少配对/消融/邻域，都保留否决原因。即使这些研究检查通过，仍需独立确证协议，`certified` 始终为 false。

## 产物与错误

- registration.json：不可覆盖的输入、代码、协议身份。
- trial.json：双轨 run_id、预算回执及全局 trial_id。
- result.json：残差筛选、每次因子权重、原始因子载荷、滚动评价、股票目标权重、成交账本和逐日实际风险。
- scores.parquet：综合信号；非股票池成员可以为空，不能因此缩小 PIT 股票池。
- error.json / error.log：日期、字段、证券或约束失败原因；`evaluated=false`、`metrics={}`。CLI 返回码为 3，不输出成功曲线。
- family_registration.json / family_result.json：整个案例族的预登记及全部结果，不自动挑选历史最佳配置。

目标风险约束和实际成交风险不是同一件事。实际越界会保留完整成交事实及风险否决，不会伪造目标成交，也不会自动认定组合有效。本版无实盘下单功能。

## 2026-11-02 审计修复

- 优化器、因子权重投影及风险平价输出必须为有限值；NaN、Inf 或错误形状直接报错。
- 新优化目标生效时，将旧订单未成交部分以 TARGET_REPLACED 取消，保留已经成交的数量。非调仓日仍执行正常挂单续试。
- 流动性和冲击计算接入交易起点之前的最多 20 日行情，严格拒绝包含交易起点或未来日期的预热数据。历史只用于估计，不产生起点前交易。
- 历史因子确证必须存在与 run_id、hyp_id 和合同绑定的成功发布结果；只有入口记录不再视为完成确证。
- 结果文件先完整序列化和写入临时文件，再原子发布；序列化失败不遗留带 COMPUTED 标志的残缺结果文件，也不覆盖旧实验。
- 单次运行与案例族冻结代码及清单身份，执行前后核验；案例族同时检查实际解析后的假设注册表路径，防止相同相对路径指向不同注册表。
- 每个扫描参数要求双侧邻域；这仍不能证明全部参数空间平坦，结果只覆盖登记的参数和取值。
- 案例族的前置检查失败同样留下 error.json / error.log；不发布成功比较。

## 执行稳健性 v1

本版按本次对话中的 v1 评审与用户“进行优化”授权实施。开发范围为优化器、正式运行入口、配对报告和回归测试。通过任务分支回退本次提交可恢复原接口行为。

在单次 manifest 的 risk 中设置 execution_mode，支持 baseline、constraints、costs。默认 baseline。三种模式分别使用既有交易惩罚、增加方向额度、再替换为逐股成本。所有案例提供同一份 inputs，模式只决定优化器使用哪些输入。

inputs 可增加四份 Parquet，均须覆盖完整行情日期和证券轴，字段名如下。

| 输入键 | 单位及含义 |
| --- | --- |
| trade:buy_capacity | 单次调仓最多新增的股票权重，0 到 1 |
| trade:sell_capacity | 单次调仓最多减持的股票权重，0 到 1 |
| trade:linear_cost | 每单位绝对权重变动的非负成本系数，替换统一 cost_penalty |
| trade:quadratic_cost | 权重变动平方的非负成本系数 |

constraints 模式要求两份额度。costs 模式要求全部四份。零买入和零卖出额度锁定现有持仓，单边零额度只限制对应方向。股票失去新增配置资格时，卖出额度仍限制其可清算数量。现有持仓与硬风险上限冲突时保留失败诊断。

这些输入必须是决策时已知的预测，来源、可用时点、额度计算的净值口径以及成本估计单位在 scope.data_version 和 scope.costs 中记录。容量以组合净值比例表达，数据提供方须按预先冻结的资本口径生成，不能把事后成交量、次日涨跌停或未来净值回填到决策日。运行器仅按决策日读取，检查完整性并冻结文件摘要；文件摘要无法验证数据来源的真实性。成本系数须和 Alpha 代理的效用尺度一致，本版不自动校准预期收益或成本。

优化器先检查股票上下限，再用 HiGHS 检验满仓、暴露、换手等线性约束是否存在可行解，随后进行原风险目标求解。failure_kind 区分 bounds_infeasible、linear_infeasible、linear_solver_failed 、tracking_error_infeasible、te_feasibility_unresolved 和 objective_solver_failed。TE 不可行诊断要求风险数值下界超过登记上限；未能建立可行点或下界时保留未决诊断。诊断包含约束最小余量、绑定股票数量和预测成本。

监控新增 target_actual_l1_including_cash，为实际成交后持仓与最近一次决策目标的股票权重 L1 距离，加上现金权重差。它同时受价格漂移和未成交影响。已有 tracking_error 字段仍表示按实际持仓和当日风险模型计算的预测 TE。

执行案例族沿用 --family 入口，配置格式为

```json
{
  "mode": "execution_v1",
  "cases": {
    "baseline": "baseline.json",
    "order_reverse": "order_reverse.json",
    "constraints": "constraints.json",
    "costs": "costs.json"
  }
}
```

至少一组 order_ 案例使用明确登记的不同因子顺序。其余两组只改 risk.execution_mode，分别设置 constraints 和 costs。所有案例共享输入文件字节、假设注册表和其他实验设置。顺序案例保持 baseline 模式。随机顺序应在运行前固定并写进各 manifest 的 factor_ids。每组走 run_manifest、独立消耗一次探索预算并保存成交账本，失败案例保留在 family_result.json。报告给出相邻消融差值、顺序收益和换手方差、逐次原始因子载荷差异、目标成交偏离和风险越界天数；顺序案例不全成功时不计算完整顺序方差。

验收包括锁仓及单边额度、成本与换手响应、未来预测行扰动、清单一致性、正常四案例入口以及既有成交回归。真实研究评价需要来源完整的预测面板、合格因子池、冻结清单及预算。本版新增接口和诊断，统计显著性、收益改善和独立确证需后续真实实验给出。


### 第二轮诊断和顺序报告

用户在 v1 交付后以“继续优化”授权本轮改进。范围为既有优化器诊断、成本边界、顺序报告与对应回归，沿用当前任务分支和 PR。回退本轮提交可恢复 v1 行为。

当线性可行点超过 TE 上限时，先在相同线性约束下最小化主动方差。随后在候选点构造方差的凸切平面，并用线性规划求切平面在可行域的最小值，作为数值下界。下界扣除 1e-8 方差容差后仍超过 TE 上限平方加 1e-8 时，报告 tracking_error_infeasible，并保存 TE 下界与上限。若下界未证明冲突、候选点也未通过完整约束复核，报告 te_feasibility_unresolved。成功修复的低风险点用作收益成本优化的初值。主目标加入解析梯度，记录 tracking_error_feasibility。

数值下界依赖风险矩阵半正定、线性求解器结果与明确容差。风险求解器的 success 标记本身不能证明 TE 不可行，返回点仍需逐项检查。该诊断不会自动放松风险上限。

顺序案例要求互不重复。新增 order_target_weight_differences 按案例和调仓日期报告目标股票权重 L1 差异。原始因子载荷差异沿用现有数组结构。失败案例使 readiness 增加 case_failures；任一顺序案例失败时仍不报告完整顺序方差。


### 从决策日行情生成交易预测

使用与多因子清单相同的 `MultiIndex(field, code)` 行情 Parquet。生成器需要人民币成交额 `amount` 以及明确的 `is_listed`、`is_delisted`、`is_suspended`、`has_market_row`、`universe_member` 状态。命令示例中的资金和成本为演示参数，应替换为实验登记值。

```powershell
python -m scripts.build_multifactor_execution_forecasts --panel inputs/panel.parquet --output outputs/forecasts_v1 --data-version snapshot-v1 --capital-cny 10000000 --participation-rate 0.05 --linear-cost-bps 4 --impact-bps-at-capacity 10
```

额度采用截至决策日收盘的最近 20 个面板交易日，取至少 5 个有效正成交额观测的均值，乘参与率、除以固定参考资金，最大为 1。停牌、未上市、已退市、无行情行及有效历史不足时额度为零。股票退出当日股票池后，买入额度为零，符合交易状态时仍可卖出。次日成交量和涨跌停继续由成交引擎处理。

线性系数等于给定的基点数除以 10000。二次系数用额度处的平均冲击率除以该股票的额度比例，因此交易量达到额度时，每单位交易对应预设的平均冲击率。费用参数是研究假设，需要与 Alpha 代理使用的效用尺度配合。

成功生成后，`receipt.json` 记录输入与输出摘要、日期、参数、覆盖率及四份 Parquet 路径。将回执中的 `inputs` 合并进各案例 manifest，并在 `scope.data_version` 和 `scope.costs` 记录回执摘要与对应参数。资金和参与率应与实验配置相配，参考资金固定为登记金额。输出目录要求新建。只有全部面板写完后才发布回执，出现中途写入错误时应使用新目录重试。该命令只准备预测输入，回测仍由原有 `--family` 入口运行。
