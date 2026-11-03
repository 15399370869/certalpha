# 研究记忆分类与反馈边界

`certalpha/kb_indexer.py` 生成 v2 `data/knowledge_profile.json`。它把记忆分为：

- `general_rules`：用户明确要求及当前代码合同中的字段、语法和时序规则，逐条带来源。
- `experiment_observations`：仅含可证明来自探索阶段的单次观察。每条绑定指标区间、数据区间、股票池、协议名/版本/指纹、代码与数据指纹。收益指标还需明确的成本假设。
- `quarantined_observations`：只保留运行 ID、隔离原因和缺失字段，不保存可注入的指标或失败摘要。

搜索提示词只读取前两类。旧版缓存自动失效；历史胜负不再自动汇成跨协议家族通过率、设计原则或生成优先级。终审 `confirm` 结果即使被错误标为探索，也不进入提示词。未明确标注阶段的旧运行同样被隔离。

探索运行若要开放反馈，历史行或报告快照须由可信的运行器写入 `research_memory`：

```json
{
  "phase": "exploration",
  "metric_interval": {"start": "2020-01-02", "end": "2022-12-30"},
  "exploration_cutoff": "2023-08-31",
  "holdout_touched": false,
  "feedback_allowed": true,
  "cost_assumption": {"buy_bps": 2.5, "sell_bps": 12.5}
}
```

索引还会校验指标区间位于数据区间内，且结束日不晚于探索截止日。`research_memory` 不能由人工重命名状态或提示词推断生成；应在探索/终审分离及 PBO 封存问题修复后，由运行器依据实际数据访问记录写入。当前历史没有这份证明，因此安全结果是 **零条实验观察回流**。这个门控不代表已完成端到端封存证明，也不代表“加入记忆有效”；后者需要预注册的无记忆/受控记忆/规则搜索对照实验。

验证：`python -m pytest tests/test_memory_scope.py -q --basetemp .pytest_tmp_memory`。生成端的相关回归脚本为 `tests/test_state_llm.py`、`tests/test_ops_pack.py`、`tests/test_kb_rag.py` 和 `tests/test_governance_adversarial.py`。
