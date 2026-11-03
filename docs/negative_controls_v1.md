# 负对照与安慰剂体系 v1

## 它验证什么

正 IC 只能说明某个信号在一个样本中呈现正相关，不能证明研究流水线有能力拒绝无效信号。负对照体系反过来测试系统：当经济关系被故意破坏、数据被错位、未来信息被注入时，流水线是否仍会误放行。

本体系把控制项分为四类，判据不能混用：

1. **零假设/安慰剂**：标签时间置换、股票代码置换、截面随机信号、时序随机信号。检查 BH-FDR 后的发现数、误放行率和聚合 RankIC。
2. **确定性拒绝**：常数因子、行业哑变量伪因子。常数必须因零截面方差被拒绝；行业伪因子必须在与生产一致的行业中性化后失去截面方差。
3. **对抗检测**：未来标签、已知泄漏因子、列错位、提前一日。必须在经济评价前被字段可得时点、轴身份合同或截断重算门禁拦截；“回测后表现差”不算检测成功。
4. **变形与因果敏感性**：严格单调变换应保持截面排名和 RankIC；符号翻转应使 RankIC 反号；延迟一日是合法的因果敏感性检查，表现改善只触发复核，不自动判泄漏。

用户清单中的“延迟一日和提前一日对照”在实现中拆为两个独立门，因此协议共有 13 个独立 `control_id`。

## 预注册与不可变性

权威协议为 `profiles/pku_certalpha/negative_control_protocol_v1.json`。协议冻结：

- 16 个随机种子；
- 20 交易日时间块；
- 最小 200 个有效日、20 只股票；
- BH-FDR、聚合 RankIC、误放行率、拦截率和数学不变量阈值；
- 缺行业数据、缺生产门禁证据或缺 scope 指纹时一律 `insufficient`；
- 运行时不得覆盖阈值，结果只能用新 run ID 追加。

每份真实数据报告必须绑定股票池、起止区间、统一评价协议、代码、数据和对应 SHA256。没有这些绑定，不能将控制结果写成通用结论。

## 运行

机制自检：

```bat
.venv\Scripts\python.exe scripts\negative_control_audit.py --selftest
```

真实宽面板：

```bat
.venv\Scripts\python.exe scripts\negative_control_audit.py ^
  --factor factor.parquet ^
  --label label.parquet ^
  --industry industry.parquet ^
  --industry-neutralization-enabled ^
  --scope scope.json ^
  --guard-evidence guard_evidence.json ^
  --delay-lookahead false
```

`guard_evidence.json` 必须来自生产静态/PIT/完整截断重算门禁，覆盖四个对抗控制，并明确 `detected` 与 `stopped_before_evaluation`。调用方不能用手填的“回测不显著”替代拦截证据。

## 当前证据状态

已生成带哈希的合成机制自检报告，证明控制构造、统计判据、泄漏/错位拦截接线与报告完整性验证可以执行。它不属于真实市场证据，`verify_report(..., require_real_data=True)` 会明确返回不可发布。真实 A 股数据上的 16 种子结果仍需按冻结数据、统一股票池和统一评价协议正式运行；在此之前只能说“负对照框架已实现”，不能说“项目已证明不会误判无效因子”。

