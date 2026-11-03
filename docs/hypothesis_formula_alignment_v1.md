# 论文主张与公式对应检查 v1

用户已在本次会话明确批准“三层记录、复用既有检查与人工复核、语义未复核只入探索、反例与回归验收”的范围。实现沿用现有文献提取、EvidenceUnit、金融任务偏离检查和人工复核账本；未创建另一套文献系统，也未修改已冻结的模拟账户。

## 三层记录

候选使用 `formula_alignment` 对象，包含：

| 字段 | 含义 | 必要内容 |
| --- | --- | --- |
| `paper_support` | 原文支持什么 | 每条证据的 evidence_id、market、sample_period、population、frequency、temporal_scales、mechanism、signal_scope，以及 variables 中的名称、定义与类别 |
| `transfer_inference` | 我们推断什么 | target_market、rationale、different_conditions、changes；每个变化写 rule_id 和 reason |
| `implementation` | 实际实现什么 | expression、fields、frequency、signal_scope、sorting、windows 和 timing |

`field_mapping.paper_variable` 引用原文变量名称，可加 evidence_id 明确引用哪条证据。每个实际字段有且只有一条映射；transformation 必须是表达式中的实际子表达式；availability_phase 为 open/close/publication，lag_bars 必须与 AST 中该字段所有使用路径的最小滞后一致。公告字段还需明确 point_in_time。

`windows` 逐个记录带窗口算子的 operator 与 bars，包括重复调用；不把日、周、月、季度窗口混为一个数值。`sorting` 区分 none、time_series、cross_sectional、cross_sectional_and_time_series。`rank` 按横截面解释，`ts_rank` 按单股票历史解释。

时间检查只验证声明与表达式的一致性。它不能代替逐字段真实发布时间、数据契约和全链无前视验收。当前支持 before_open / after_close 两种决策阶段；收盘后信号不得声明本 bar 已执行。

## 状态和准入

- 引文真实性仍由原有 citation_check 和 H1–H10 检查报告。
- `structural_status=CONSISTENT` 仅表示声明与程序能观察到的结构一致。
- `semantic_support_status=PENDING_REVIEW` 表示尚无当前版本的可信语义复核，不能自动升级为理论已验证。
- 既有人工作业记录的可信批准可形成 HUMAN_REVIEWED_SUPPORT；可信拒绝与修改要求保留为 HUMAN_REJECTED / NEEDS_REVISION。
- 结构有错或语义未获复核的候选归 EXPLORATORY_IDEA_ONLY，不能使用正式 mine 预算；有引文锚定但未复核通常停留 T2。T4/T5 仍需既有流水线效果证据，不能仅凭语义复核获得。

程序复用 `finance_nli.deterministic_task_drift`；另标记 MARKET_TRANSFER、FREQUENCY_CHANGE、FUNDAMENTAL_TO_MARKET_PROXY 和 VARIABLE_PROXY_SUBSTITUTION。时间序列动量改横截面、季度财务变量改日频价格代理等变化必须明示。披露变化不等于证明变化合理，也不等于整条公式由论文直接支持。

## 接入与复核

提取提示、ExtractedFactor、ef_to_card、evaluate_hypothesis、gate_factors、hypothesis_registry.jsonl 和 Markdown 研究笔记均保留三层记录。报告不截断三层内容，语法检查不再显示无条件“验证通过”。旧登记行缺少绑定复核证据时，读取后按探索处理，不覆盖旧文件。

`evaluate_hypothesis(..., semantic_context=...)` 和 `gate_factors(..., semantic_context=...)` 接收调用方提供的外部上下文，包含 `claims`、`page_stores` 和 `review_ledger` 路径。复用现有 knowledge_model 的原文页定位、金融 NLI 与签名人工复核检查；候选或 LLM 自填的 approved / pass / semantic_support_verified 不具有批准效力。

`formula_alignment_check.binding_sha256` 绑定具体公式、三层陈述、字段映射、预期方向、持有期、机制、证伪条件、风险说明和原文证据。复核 claim 的 `financial_nli.implementation_spec.alignment_sha256` 必须匹配该值；将此绑定写入 claim 后，使用项目既有人工复核流程审阅完整三层记录并生成复核事件。原来对其他公式的批准不能直接搬用。公式、代理、窗口、时点或证据变更后必须重新复核。

CLI 示例：

```text
python -m certalpha.hypothesis_evidence_gate --card card.json --evidence evidence.json --text-store texts.json --pool pool.json --semantic-context semantic_context.json --out report.json
```

CLI 报告保留候选与证据，供登记和复核读取。没有可信复核上下文时正常返回探索状态，退出码 2。模型给出的 ENTAILED 不能单独放行。人工批准本身也不是数学上的语义保证，报告保留“已有人工复核”的准确含义。

搜索策略再次检查当前公式绑定，不仅看旧 VERIFIED 标签；同一字段族的一条已复核公式不授予该族所有参数变体资格。一个搜索臂若包含尚未逐公式复核的变体，仍应进入探索区。

## 验收与回退

新增反例涵盖：真实成交量引文配价格公式、时间序列转横截面、季度财务转日频价格、未披露代理变化、错误窗口、虚报滞后、同收盘执行、模型自填通过、伪造人工状态、真实复核后的版本改动、可信拒绝及旧登记行绕过。正向用例使用隔离测试密钥和测试账本，验证现有人工作业批准可解锁当前公式，且 T4/T5 仍需流水线条件。测试审批不是实际论文的人工复核记录。

回退仅回退本轮代码补丁；历史原文、人工复核账本、研究记录和冻结账户不重写。现有 paper_miner.py 含其他任务修改，本轮保存了独立补丁与前后哈希，只提交本轮差异。
