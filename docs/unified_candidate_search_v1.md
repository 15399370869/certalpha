# 统一候选对象与搜索奖励合同 v1

## 为什么必须先统一

随机搜索、规则网格、AlphaScore、TPE、Thompson Sampling、受限遗传规划和
LLM 提案如果使用不同的候选身份、查重规则或奖励函数，对照结果就无法解释。
本合同先固定候选表示与奖励分解，再允许搜索器比较“下一步试什么”。

权威协议：`profiles/pku_certalpha/unified_candidate_search_protocol_v1.json`。

## 候选对象

所有可评价候选必须包含：

```json
{
  "candidate_id": "...",
  "expression": "...",
  "canonical_expression": "...",
  "ast_hash": "...",
  "operator_family": "...",
  "parameters": {},
  "economic_hypothesis_id": "...",
  "parent_candidates": [],
  "generation_method": "...",
  "complexity": 0,
  "similarity_cluster": "..."
}
```

`ast_hash` 是完整 64 位 SHA256；`similarity_cluster` 会归一数值参数和顶层方向，
用于识别窗口或方向不同但结构相似的候选。两者不能混用：同簇不等于同一表达式。
遗传规划子代必须列出真实父候选 ID，不能再使用易变的种群数组下标。

AlphaScore 和 LLM 提案通过 `candidate_from_record` 进入同一对象，不设专用捷径。
正式候选必须关联真实 `economic_hypothesis_id`；`EXPLORATORY_UNLINKED` 只允许探索
账本，不得晋升为正式因子。

## 统一奖励

新搜索对照的奖励为：

```text
0.50 × 样本质量
− 0.10 × 换手惩罚
− 0.10 × 成本惩罚
− 0.05 × 复杂度惩罚
− 0.10 × 既有因子相关性惩罚
− 0.10 × 不稳定性惩罚
− 0.05 × 数据缺失惩罚
```

每个分项、原始输入、归一化结果和合同 SHA 都写入 `reward_record`。正式 campaign
只接受 `inner_oos_quality`；该读数固定为 mine 区间内四个连续时间块的组合质量：
`clip(0.7×块均值/0.03 + 0.3×最差块/0.02,-1,1)`，每块至少 20 个有效交易日。
它会被优化器看到，因此只是搜索期 inner-validation，不是独立 outer/holdout 证据。
探索链缺少内层评价时，可以使用明确标注的 `exploratory_mine_proxy`，但该读数不得
被称为样本外质量，也不能支持“搜索器有效”。

成本优先读取评估器的 `total_cost_bps`；没有组合层成本时，探索链按实际换手乘以
冻结往返成本假设估算，并保留假设。缺少换手、覆盖率、稳定性或相关性时，奖励为
`insufficient_metrics`，而不是把缺失项当作零惩罚。

## 工程失败隔离

静态失败、重复、前视失败、认证失败、执行异常和候选身份不一致：

- 仍进入完整候选账本和试验预算分母；
- `reward=null`；
- `reward_update_eligible=false`；
- 不更新 TPE 后验；
- 不更新 Thompson Sampling 后验；
- 不进入遗传规划父代种群。

经济评价完成但门槛未通过的 `mine_rejected` 不属于工程失败：它带着真实负奖励更新
搜索器，避免只学习幸存样本。

## 历史协议边界

`factor_lab_protocol_v1.json` 及其已冻结历史报告继续保留原奖励，不回写、不覆盖。
新 v2 对照链使用本合同。不同合同的历史结果不能直接拼成同一排行榜；若要比较，
必须在同一代码、数据、预算和统一奖励合同下重新运行。
