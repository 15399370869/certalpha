# 执行与交易成本协议 v1.1（C0 冻结件 · P0 印花税单位修正）

- 协议 ID：`retired_source_execution_cost_v1_1` · schema `execution-protocol-v1`（schema 兼容）
- 冻结日期：2026-09-27 · 状态：`EXECUTION-DESIGN-FROZEN` · 取代 `retired_source_execution_cost_v1`（印花税单位错误 → `EXECUTION-PROTOCOL-V1-SUPERSEDED-UNIT-ERROR`，见 `execution_protocol_v1_erratum.md`；v1 旧件字节不变、零真实 outer 运行）
- 权威件：`docs/execution_protocol_v1.1.json`（canonical，自哈希规范序）
- 本镜像与 JSON 的绑定：`json_sha256 = d08e05de7f73626aa54a910f8929f15d8c1a9e065f1e2e007ffa0f2adb3129b4`（md 与 JSON 逐节对应，改任一字节该哈希即失配）
- 参数标注：`source`=有外部依据（附来源）｜`scenario`=情景假设（明确非实测）｜`derived`=由其他冻结值推导。**零"运行后再决定"参数**（C0 退出判据）。
- 修订记录：2026-09-27 C1 实现前补全三处未冻结键（CASH_CAPPED 固定优先级键 / `orders.output_sort` / pretrade t−估值时点= t 收盘）；补全时**无任何执行结果可见**，补全即重钉上行哈希（JSON `amendments` 字段同记）。
- 修订记录②（公式级，同日，同"零执行数据"前提）：`order_horizon_days=5`（scenario）｜成交价合成 `fill=round(ref×(1±(滑点+冲击)/1e4))` 单次舍入（scenario）｜冲击 V0=`ref×intent` 解循环（derived）｜滑点/冲击归因分摊残差入冲击（scenario）｜TopK 取整 `k=max(1,floor(p×N))`（scenario）｜拒单标签序=资格矩阵数组序（source）。JSON `amendments` 第二条同记，哈希已重钉。
- 修订记录③（状态机级，同日，同前提）：同票参与率竞争序（卖=`signal_date,instrument,order_id` 升序，scenario；买=已冻结 cash_priority）｜`full_exit= target.weight==0 或 |intent_value|≥pos_value`（清仓允许卖尾仓，scenario）｜`intent_value=round_half_up(d_w×equity)` 到分（scenario）｜执行日缺 bar 行→按 SUSPENDED 阻塞结转；持仓估值缺 t close bar→E016 硬错；可成交单缺 liquidity→E016 硬错。JSON `amendments` 第三条同记，哈希已重钉 `32fbf15c…`。
- 修订记录④（**P0 单位修正**，同日，零真实 outer 结果前提）：印花税 `rate_bps` 100→**10**、50→**5**（规格 §7.2 原文即为「卖出按千分之一…OOF 期间应使用 10 bps」；v1 转录时放大约 10 倍：100bps=1% ≠ 千分之一=0.1%），`oof_window_applicable` 100bps→**10bps**；日历区间补 `rate_decimal`+`example`+`effective_to`；新增顶层 `units` 单位定义块（bps=0.01%、金额=分、权重/参与率=decimal、half-up 舍入）；`supersedes` 字段钉 v1 旧哈希 `32fbf15c…`（旧件不改动，作 superseded 证据）。JSON `amendments` 第四条同记；v1.1 哈希首钉见上行。

## 0. 边界（先答"为何该关心"）

成本模块是无成本 OOF 的**独立后处理与执行仿真层**：不改训练、不回写选型、不改变 0.36829（provisional development OOF, no-cost）的定义，也不把成本情景用于当前协议的 outer 选优。它回答三件事：信号能否成交、成本如何侵蚀、风险与容量是否可接受。

- 允许立即做：纯函数核心 + schema + 历史费率表 + 合成测试 + PIT 前缀不变测试 + 报告骨架 + preflight 门；对人造价格/信号运行（零真实 outer 标签）；生成未来真实运行的字段清单与授权检查。
- 仍然禁止：outer apply/score、holdout/final、云 replay、消费第 5 批；用真实 outer 成本后结果挑滑点/冲击系数/TopK/换仓频率/λ/模型；把情景成本说成逐笔真实成交成本。
- 两份待裁决件维持 PENDING；本协议不构成任何运行许可。

## 1. 时间线（PIT）

| 决策点 | 冻结值 | src | 要点 |
| --- | --- | --- | --- |
| 信号形成 | t 收盘后 | source | 只用 t 日决策截止已知信息 |
| 目标生成 | t 收盘 | source | 停牌若 t+1 才知，不得 t 日提前剔除 |
| 执行参考价 | t+1 开盘 | source | 禁止用 t+1 close 反推当日最佳成交方式 |
| 持仓估值 | 原始（未复权）收盘 | source | 复权只用于收益比较 |
| 冲击数据 as-of | t 收盘 | source | ADV20/σ20 只允许 t 及以前 |
| 参与率分母 | t+1 执行日当日成交量 | source | 执行时点市场约束，非决策信息 |

## 2. 股票池与选择

- 股票池：按日 instrument_state 历史快照（source，禁今天股票池回填）；上市 <20 日禁买（scenario，风险退出卖 allowed）；ST 禁买/允许风险退出卖；退市整理允许卖至最后可见日。
- 选择：score 最高 Top10% 等权（source）；权重和 ≤1，剩余现金（source）；宽度网格 Top1%/5%/10%/20%（scenario）；Top1 仅展示性压力情景（scenario，不当唯一结论）。
- 再平衡：信号驱动频率（source，其他频率仅敏感性且禁用 outer 结果挑优）；先卖后买；A 股当日卖出资金当日可用买入（source）。

## 3. 情景网格（全部 scenario，报告全格点展示、不择优）

- 资本：100 万 / 1000 万 / 5000 万 / 1 亿 CNY。
- 单票日成交额参与率：1% / 2.5% / 5%（25% 仅压力测试）。
- 滑点：2 / 5 / 10 bps 每边（日线估不出真实盘口滑点，非"测得的真实滑点"）；零滑点仅并列核对、不作推荐净结果。
- 公式：`buy_fill = ref×(1+bps/1e4)`，`sell_fill = ref×(1−bps/1e4)`。

## 4. 冲击模型（impact stress，非经验估计）

- `impact_bps = min(cap_bps, k × σ20 × sqrt(order_value/ADV20) × 1e4)`；k=0.5（scenario）、cap=100bps（scenario）、σ/ADV 窗口 20 日（source）。
- 历史不足规则：≥5 日用可得窗口，<5 日直接用 cap（scenario，保守）。
- 买卖两侧都使成交价变差（source，必须镜像测试）；order_value 与 amount 同币种同单位（amount 必须已=价×量）。

## 5. 费用

- 佣金：`max(rate×|fill_notional|, minimum)`，rate=2.5bps、min=5.0 CNY（均 scenario）；**逐订单×证券×方向**计提，首版不合单（source，预注册）；四舍五入到分（round_half_up_to_cent）。
- 印花税：仅卖出（source）；历史税率日历 1990-01-01 起 **10bps**（rate_decimal=0.001，例：100,000 CNY 卖出名义 → 100 CNY 印花税）、2023-08-28 起 **5bps**（rate_decimal=0.0005，例：100,000 CNY → 50 CNY）（source，规格 §7.2 + 财政部减半公告）；**OOF 窗口适用 10bps**（derived：三个外折最晚 2023-08-07 → 禁用今天 5bps 回填）；到分舍入（half-up）。`1 bps = 0.01% = 0.0001`，所有费率字段 bps+decimal+example 三联标注（JSON `units` 块）。

## 6. 订单与成交状态机

- 意图量：`pretrade_w = pos_value(t−)/equity(t−)`；`Δw = target − pretrade_w`；`intent = Δw × equity(t−)`（source）。**t−=t 日收盘（决策时点）**：`equity(t−)=cash(t−)+Σqty×close(t)`，禁用 t+1 open 做预交易估值（PIT 边界）。
- 手数 100 股一手向可执行方向取整；卖出仅"清仓方向"允许卖不足一手尾仓（source）。
- 守恒恒等式（每日断言）：`intent_qty = fill_qty + cancelled_qty + outstanding_qty`。
- 成交模型：确定性成交量上限（source，禁随机成交概率——不可复现）。
- 资格矩阵：停牌双向拒绝（SUSPENDED，持仓原样）；一字涨停买拒卖放（LIMIT_UP）；一字跌停买放卖拒（LIMIT_DOWN，风险继续计入）；上市<20 日买拒卖放（NEW_LISTING）；ST 买拒卖放（ST）；现金不足按固定优先级缩量（CASH_CAPPED，**优先级=先卖后买；买按 Δw 降序，同分按 instrument 升序**）；参与率超限截断至上限（PARTICIPATION_CAPPED）。
- 跨日：未成交进 outstanding，按预注册 horizon 遗留或取消（source，禁凭空成交）。
- 输出排序（source）：orders/fills/fees 按 `(date asc, side_rank SELL=0<BUY=1, instrument asc)`；targets 按 `(date, instrument)`；JSON 序列化键序=dataclass 字段声明序。

## 7. 账户核算与三曲线

- 金额单位：整数分（source）；逐笔与汇总差异必须为零；舍入残差入显式字段、不静默。
- 恒等式：`cash_end = cash_begin + sell_proceeds − buy_cost − commission − stamp_tax + corp_actions`；`positions_end = positions_begin + buys − sells + corp_actions`。
- 日断言：现金勾稽、无未解释负现金、无卖空、无权重 >100%。
- 三曲线：official gross（历史口径冻结不动）｜execution gross（实际成交仓位、费用/滑点/冲击置零）｜execution net（逐订单扣佣金/印花税/滑点/冲击）。
- 公司行动 v1：现金分红与拆股入账（PIT 表）；禁复权价成交、原始价记现金。

## 8. 成本瀑布（梯子顺序冻结）

`official→perf 映射残差 → 信号延迟 → 不可成交 → 手数取整 → 现金约束 → 参与率截断 → 佣金费率 → 最低佣金补差 → 印花税 → 滑点 → 冲击`

各项加总 = official gross 与 execution net 总差额，误差 ≤1 分（或预注册容差）；滑点与冲击在成交价组成中显式分解、**只归因一次**。

- G8 零成本基线：`整数手数+全额可成交+参考价+零费用`，容差 20bps 权益（scenario，手数/时点映射残差上限）。

## 9. 指标（C3 报告口径）

预测（IC/RankIC/ICIR/胜率）｜收益（累计/CAGR/年化均值/超额/Top1/TopK/多空差，gross 与 net 同屏）｜风险（年化波动/Sharpe/Sortino/最大回撤/回撤期/Calmar；rf=0、年化 252 日，rf 为 scenario、252 为 source）｜分布（胜率/盈亏比/偏度/峰度/最差日月/VaR95/CVaR95，三折样本少不称尾部稳定）｜交易（单双边换手/订单数/成交率/延迟率/未成交率/持仓数/集中度，数量与金额两套口径）｜成本（总 bps/分类/逐订单/日/折/占 gross alpha 比例，最低佣金单列）｜容量（资本—净收益曲线/参与率分位/冲击分位/拐点，场景估算）｜稳定性（逐折/逐年/牛熊=指数 ±20% 滚动事前定义/TopK×成本网格敏感性）。
辅助指标（ICIR、RankIC 胜率、Top1 年化、多空差）可展示但**不计入最终总分**。

## 10. 不变量与 PIT 门

- 唯一键无重复、时间严格单调、单位固定；缺价格/负量/负费/未知状态/税率区间空洞 → 一律报错（fail-closed，禁静默填零）。
- 浮点汇总以整数分或 Decimal 完成；序列化与输出排序固定，重复运行 bytewise 一致。
- PIT 前缀不变测试：截断至任意 T 与全量运行，T 以前 targets/orders/fills/fees/positions 逐字节一致（G3，发现未来信息泄漏最有效的门）。

## 11. 门与阶段退出

G1 纯核心确定性｜G2 严格输入 fail-closed｜G3 PIT 前缀｜G4 方向性费用（买入无印花税、税率切换日无 off-by-one）｜G5 滑点/冲击单调对称｜G6 成交状态机数量守恒｜G7 账户逐分勾稽｜G8 零成本等价｜G9 容量单调｜G10 故障原子性（要么整包发布要么零变更，重跑幂等）｜G11 证据绑定（哈希篡改即验证失败）｜G12 官方不干扰（official 对象哈希不变）｜G13 真实数据授权（无授权与 scope token 即拒绝）。

- C0 退出：全部参数有来源或标 scenario，零"运行后再决定" ✅（本件）
- C1 退出：G1/G2/G4/G6/G7 通过
- C2 退出：G3/G5/G9/G10/G11 通过，生产数据路径零访问
- C3 退出：G8/G12/G13 通过；HTML/JSON 数值来自同一 metrics 文件
- C4 退出：候选包标记 `OUTER-EXECUTION-NOT-AUTHORIZED`，无真实结果文件
- C5：仅在成本后基线发布后，属 v2 研究协议（新 inner/outer 预算与预注册）

发布状态链：`EXECUTION-DESIGN-FROZEN → EXECUTION-CORE-READY → EXECUTION-SYNTHETIC-PIT-PASS → OUTER-EXECUTION-NOT-AUTHORIZED → OOF-EXECUTION-NET-PROVISIONAL`

## 12. 漏洞与控制（对照 §12 表）

12 项偏误逐条冻结控制：5bps 回填（历史日历+切换日测试）、按组合收最低佣金（逐订单计提）、目标仓位当实际持仓（orders→fills→positions 状态链）、t+1 全日数据定冲击（ADV/σ 截至 t）、复权价成交（原始价交易/复权仅比较）、重复扣滑点冲击（成交价显式分解只归因一次）、看 outer 结果挑参数（网格先冻结、全格点报告不择优）、只报年化（完整风险+集中度+逐折分解）、日线场景称真实成本（标 scenario）、覆盖历史 OOF 文件（独立命名空间+G12）、卖不出仍理论换仓（冻结旧持仓持续估值+记 blocked sell）、历史股票池回填（按日 instrument state，退市/ST 不丢弃）。

---

*本件为设计与预注册协议，不是 outer 执行记录或授权凭证；与 `retired_source_execution_cost_supplement_v1.html`（v1.0 规格）配套。 本 v1.1 取代 `retired_source_execution_cost_v1`（单位错误 superseded，勘误见 `execution_protocol_v1_erratum.md`）。*
