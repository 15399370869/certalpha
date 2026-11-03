# 执行成本协议 v1.2 (retired_source_execution_cost_v1_2)

- 状态: EXECUTION-DESIGN-FROZEN (冻结日 2026-09-28)
- json_sha256: `4b5c53781270f0c8db7893e10144dd340a166e87cfc2ad7df692a68c875ab3b3`
- 取代: retired_source_execution_cost_v1_1 (`d08e05de7f73626aa54a910f8929f15d8c1a9e065f1e2e007ffa0f2adb3129b4`, 文件字节不变作证据)
- 边界: OUTER-EXECUTION-NOT-AUTHORIZED — 本协议不含任何真实执行数据/结果数值

## 修订缘起 (用户裁定, 2026-09-28, E3 枚举菜单)

64 主矩阵 + 16 宽度敏感性 + Top1 压力情景:

1. **64 格主矩阵**: 固定组合宽度 Top10%, `64 = 4 资金 × 4 参与率 × 4 滑点`。
   资金 100 万/1000 万/5000 万/1 亿; 参与率 1%/2.5%/5%/25%; 单边滑点 0/2/5/10 bps。
   固定: impact k=0.5, 佣金 2.5bps 最低 5 元/订单, 印花税按历史日历 (OOF 窗口卖出 10bps),
   调仓频率 = 原始信号频率。回答资金放大净收益、参与率下未成交比例、滑点侵蚀、
   容量约束单调性、默认策略在主要执行假设下是否仍有正收益。
2. **16 格宽度敏感性**: `16 = 4 宽度 × 4 滑点`, 固定资金 1000 万、参与率 5%。
   宽度 Top1%/5%/10%/20%。四档并列披露, Top10% 仍为协议主口径 — 此面板不是第二次选宽度。
3. **重叠 4 格**: width=Top10% @ 1000万/5% × 4 滑点已在主矩阵中 → 同 scenario_id 同结果,
   报告逻辑格 64+16+4=84, 唯一执行格 80 (64+12+4), 三折 240 fold-scenario 单元。
4. **Top1 压力 4 格**: `4 = 1 个 Top1 规则 × 1 资金 × 1 参与率 × 4 滑点`;
   width_mode=absolute_top_n top_n=1 (单票), 固定 1000 万/5%, 仅集中度压力诊断,
   eligible_as_primary=false, eligible_for_model_selection=false。
   **Top1(单票) ≠ Top1%(percentile 0.01)** — 禁用 top_percentile=0.01 实现单票压力。
   Top1 不跑完整 64 格: 避免被误读为并列候选策略/诱发挑格/单票结果由少量交易主导。
5. **全格并列披露**, 禁止按数值排序推荐; 不允许依据真实 outer 成本结果改选宽度/资金/参与率/滑点。

权威结构: 本文件 `scenario_enumeration` 节 (清单由
`scripts/build_execution_scenario_manifest.py` 从本节程序化派生, 禁手写)。

## metrics 报告 schema

`metrics_report_schema` 节冻结 `execution-metrics-report-v1` 分组与诚实性规则:
prediction 组恒 null+UPSTREAM (执行引擎不产 IC); gross 未提供时 GROSS-NOT-PROVIDED
(禁以 net 冒充); per_year/regime/capacity_knee 属面板级; result_kind 由调用方显式声明。
HTML 由 `render_report_html` 从同一 metrics 对象单源渲染。

## pin_map (双钉迁移计划)

- 场景清单 / metrics 绑定: 本文件 (v1.2) sha256。
- 输入 manifest 的 protocol 双钉暂留 v1.1 — v1.2 未变更数据契约 (deep-equality 测试为证),
  迁移与生产 input manifest 模板换代同批 (E4/E5, attestation 前) 完成, 避免双真源。

## 交叉引用

- v1.1 全部条款 (费用日历/订单/账本/闸门) 除 `selection.top1_stress` 注记外逐字节继承,
  delta 集合由 `tests/test_execution_scenario_manifest_gates.py` SM-01 深比较钉住。
