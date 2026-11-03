# 论文方法规格与因子证据等级 v1

## 1. 目的

论文进入 RAG 后，系统同时保存 PDF 原件、页级文本侧车和结构化方法规格。规格不是“AI 已完整理解论文”的证明，而是一份可逐字段核对的机器提取草稿。任何未找到直接依据的字段写为 `NOT_STATED` 或空列表，不允许用常识补齐。

## 2. 结构化方法规格

规格包含研究问题、资产类别、样本域、样本期间、预测目标、周期、特征、公式、模型、损失函数、训练方案、组合构建、成本假设、评价指标、失效条件和来源位置。除此之外还记录：

- `pdf_sha256`：绑定 PDF 原件；
- `paper_id`：固定为 `pdf:<完整64位PDF_SHA256>`；arXiv/OpenAlex/DOI 只作为 `source_id`，不得用于页级引文连接；
- `source_locations`：页码、逐字引文和页内字符偏移；
- `field_provenance`：每个字段/列表元素引用了哪些来源位置；
- `spec_sha256`：绑定整个规格内容；
- `human_review_status`：机器生成时固定为 `PENDING`；
- `extraction_status`：`EMPTY / PARTIAL / COMPLETE`，只描述字段填充率，不代表内容正确。

方法规格校验会从同一 PDF 重新抽取页面文本，再核对页码、字符偏移、引文和哈希。修改侧车、引文或规格任一内容都会失败。

## 3. 人工复核

人工决定写入追加式哈希链 `method_spec_reviews.jsonl`，不修改原规格。复核事件绑定 `paper_id + pdf_sha256 + spec_sha256`，因此旧规格的批准不能复用于新 PDF 或新规格。可信批准还要求真实交互终端挑战与仓库外部 HMAC 密钥；仅写入 `reviewer` 字符串、后台脚本或网页请求不会产生可信批准。

示例：

```powershell
$env:CERTALPHA_METHOD_REVIEW_KEY = "<at-least-32-byte-external-secret>"
.venv\Scripts\python.exe scripts\review_paper_method_spec.py `
  data\rag_pdfs\paper.pdf.method_spec.json `
  --page-store data\rag_pdfs\paper.pdf.pages.json `
  --reviewer "reviewer-id" --decision HUMAN_APPROVED `
  --note "已逐项核对论文方法与来源位置"
```

严格确证中，只要存在论文型 claim，就必须同时冻结：页级侧车、方法规格、claim 复核账本及账本头、方法规格复核账本及账本头、逐论文审批事件/证明哈希和金融 NLI 模型。缺任一项或账本与冻结头不一致，直接拒绝。

## 4. 实现类型

每个因子显示且只能属于以下一类：

1. `严格复现`：完整方法规格已可信批准，逐字段对照由系统从规格、金融 NLI、表达式 AST 和节点归因重算为 FULL，无系统适配节点、无 AI 自主节点、无矛盾或任务漂移；
2. `近似复现`：同一可信对照已通过，论文方法主体一致，但存在已披露的系统适配节点；
3. `论文启发代理`：有论文来源，但表达式只是机制代理、语义不完全一致或发生任务漂移；
4. `AI 自主假设`：没有能绑定到原文的方法或机制证据。

页面标签由服务端确定性规则生成，忽略请求体中自报的等级。

## 5. E0–E5 证据等级

| 等级 | 含义 | 最低条件 |
| --- | --- | --- |
| E0 | 无依据 | 无解释、无文献、无验证 |
| E1 | AI 解释 | 仅有 AI/人工机制描述 |
| E2 | 主题相关文献 | 有相关文献，但未证明原文蕴含该机制/方法 |
| E3 | 机制得到原文支持 | `claim_role=ECONOMIC_MECHANISM` 的 PDF 页级引文、金融 NLI 与可信人工 claim 复核均通过；样本期或指标名称等非机制 claim 不能解锁 E3 |
| E4 | 方法与论文基本一致 | 完整且可信批准的方法规格 + `METHOD_SPECIFICATION` claim + 规格/NLI/AST/节点归因的确定性逐字段映射通过 |
| E5 | 完整复现并独立验证 | 严格复现 + 从原始数据独立复算 + 不同实现 + 代码/数据/协议证书复核 + 选择审计 + seal 内容哈希复核，且等级进入 seal |

硬上限：

- 任一 `TASK_DRIFT`：最高 E3，且实现类型不得是严格/近似复现；
- 任一 `CONTRADICTED / UNSUPPORTED`：最高 E2；
- 仅有独立进程或同一代码的封存成功：不得 E5；
- 机器方法规格仍为 `PENDING`：不得 E4/E5。

## 6. 当前边界

v1 使用保守的确定性模式生成规格草稿。它擅长定位明确写出的样本、预测目标、模型、成本和指标，但不能保证恢复表格、图片公式、附录细节或隐含设定。PDF 扫描件仍需 OCR；`PARTIAL` 很常见，也应被视为诚实结果。即使人工确认 `PARTIAL` 内容抄录无误，也不足以解锁 E4；E4 要求 `COMPLETE` 且方法一致性重算通过。当前普通确证 worker 不是独立实现，因此不会自动晋级 E5。

历史知识库可由 `scripts/backfill_paper_method_specs.py` 保守迁移：只对本地 PDF 字节与记录哈希一致的文章建立完整哈希 `paper_id`、页级侧车和方法规格；无法证明的旧卡保持跳过/隔离，不补猜。迁移只证明证据身份链一致，规格仍默认 `PENDING`。
