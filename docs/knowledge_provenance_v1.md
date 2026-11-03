# 论文事实—AI 推导—工程适配知识模型 v1

## 1. 目的与结论边界

本模型不把“检索到论文”和“论文支持当前公式”视为同一件事。每条经济假设必须拆成可核验声明，每个表达式中的重要节点必须注明来源。只有通过页级原文、PDF 字节哈希、精确字符偏移和独立人工复核的论文声明，才允许标记为论文支持。

六类来源标签如下：

| 标签 | 含义 | 是否必须重新验证 |
|---|---|---|
| `PAPER_EXPLICIT` | 原文明确陈述 | 仍须检验在本项目数据与市场中的外部有效性 |
| `PAPER_DERIVED` | 可从指定原文直接推导 | 是；推导关系还须人工复核 |
| `LITERATURE_SYNTHESIS` | 至少两条已登记论文声明的综合 | 是；不得伪装成单篇论文原话 |
| `SYSTEM_ADAPTATION` | 为数据、A 股规则或 DSL 作的工程适配 | 是 |
| `AI_HYPOTHESIS` | AI 自主提出的可证伪假设 | 是 |
| `UNSUPPORTED` | 当前找不到可靠证据 | 是；不得进入确证结论 |

这些标签说明“思想从哪里来”，不等同于因子有效性结论。任何 RankIC、收益、换手或成本表现仍必须绑定区间、股票池、协议及代码/数据版本。

## 2. 强制声明结构

每条 claim 必须完整包含：

```json
{
  "claim_id": "KC1",
  "claim_text": "过去收益对未来收益具有预测信息",
  "claim_type": "PAPER_EXPLICIT",
  "claim_role": "ECONOMIC_MECHANISM",
  "paper_id": "pdf:<完整64位PDF_SHA256>",
  "pdf_sha256": "64位真实PDF哈希",
  "page_number": 7,
  "section": "3. Empirical Results",
  "quote": "页内精确原文片段",
  "quote_offsets": [120, 154],
  "retrieval_score": 0.91,
  "entailment_label": "ENTAILED",
  "financial_nli": {
    "schema": "certalpha-finance-nli-v1",
    "model_output": "绑定模型、原文和主张哈希的五分类结果",
    "paper_scope": "论文任务结构",
    "implementation_spec": "当前工程任务结构"
  },
  "human_review_status": "PENDING"
}
```

`claim_role` 必须是 `ECONOMIC_MECHANISM / METHOD_SPECIFICATION / EMPIRICAL_RESULT / DATA_SCOPE / FAILURE_CONDITION / OTHER` 之一。证据等级 E3 只认可已核验的 `ECONOMIC_MECHANISM`；E4 还必须存在已核验的 `METHOD_SPECIFICATION`。这避免把“论文提到过该市场/指标”错误升级为“论文支持该经济机制”。

非论文类 claim 也必须保留全部字段，但 `paper_id`、`pdf_sha256`、`page_number`、`section`、`quote`、`quote_offsets` 必须为空，避免 AI 给自创内容挂上虚假论文引用。`retrieval_score` 只是检索相关性，不是正确性证明。

## 3. PDF 与页级引文链

论文下载后，系统在 `rag_pdfs/` 生成与 PDF 同目录的页级侧车文件。侧车包含：

- 原始 PDF 文件名与 SHA256；
- 按物理页提取的文本；
- 每页文本 SHA256；
- 连续页码与总页数。

验证时系统会重新读取 PDF 字节、核对 SHA256、重新从 PDF 提取全部页文本、逐页对比侧车，并要求 `quote == page_text[start:end]`。侧车只是缓存，不是权威来源；即使有人同步修改侧车文本与侧车内部哈希，也无法通过 PDF 重提取对照。只给论文标题、摘要、搜索片段或模糊页码不能通过。损坏、替换、缺失的 PDF 或侧车均失败关闭。

扫描版 PDF 如果没有可提取文字，当前版本不会猜测 OCR 页码；应先生成可审计 OCR 层并重新建立侧车，未完成前标记为 `UNSUPPORTED`。

## 4. 表达式节点归因

系统从表达式 AST 自动生成重要节点清单：运算符、字段、数值窗口、算术关系和方向。每个节点必须有且只有一条归因。例如：

```json
{
  "node_key": "operator:rank",
  "node_text": "rank",
  "claim_type": "SYSTEM_ADAPTATION",
  "claim_ids": ["KC_RANK"],
  "rationale": "将时间序列信号适配为 A 股截面选股分数",
  "requires_revalidation": true
}
```

典型拆分：

- `过去收益` → `PAPER_EXPLICIT`；
- `rank()` → `SYSTEM_ADAPTATION`；
- `60` 日窗口 → `AI_HYPOTHESIS`，除非论文明确给出该窗口；
- `A股横截面应用` → `SYSTEM_ADAPTATION`；
- 无法找到可靠依据的方向或阈值 → `UNSUPPORTED`。

表达式出现未归因节点、归因引用不存在的 claim、节点文本不一致，或工程/AI 节点未声明 `requires_revalidation=true`，合同均不能晋级。

## 5. 独立人工复核

对话模型只能生成 `PENDING`，不能自行把论文声明批准为 `HUMAN_APPROVED`。人工复核通过独立命令写入哈希链账本：

```powershell
.venv\Scripts\python.exe scripts\review_knowledge_claim.py `
  --contract <待复核合同.json> `
  --claim-id KC1 `
  --reviewer <复核人> `
  --decision HUMAN_APPROVED `
  --note "已对照PDF页码、引文和推导关系" `
  --out <复核后新合同.json>
```

工具不会覆盖原合同，而是生成新文件；账本默认位于 `certalpha_runs/claim_human_reviews.jsonl`。复核键绑定声明文本、类型、PDF 哈希、页码、章节、引文与偏移。上述任一内容改变，旧批准自动失效。账本采用文件锁、顺序号、前序哈希和事件哈希，破链时拒绝读取。

该命令只接受真实交互终端，并要求复核人输入同时绑定 decision、claim ID、PDF 哈希前缀和页码的确认短语。网页服务、对话模型与无终端后台任务不能直接写入批准事件。

## 6. 对话、RAG 与七段式合同门禁

论文下载流程会把原 PDF、PDF SHA256、页级侧车名称及侧车 SHA256登记到来源账本和 RAG 文章卡片。RAG 页面显示侧车是否能重新核验；“已下载”不再等于“可引用”。

对话产生可执行因子合同时，除原有七段式字段外必须提供 `knowledge_model`。门禁同时检查：

1. 来源卡是否指向本地已校验 PDF；
2. 论文 claim 是否能解析到真实页级侧车；
3. 引文是否为精确页内切片；
4. entailment 是否为 `ENTAILED`；
5. 金融 NLI 模型输出是否绑定当前原文与主张，五类概率是否合法；
6. 确定性任务漂移规则是否发现 TSMOM/横截面、资产、目标、尺度、方法、优化目标、收益定义、因果或工程适配偏离；
7. 人工复核账本是否存在与当前声明和 NLI 结果完全绑定的批准事件；
8. 表达式所有重要节点是否完成归因；
9. AI/工程适配/无证据节点是否明确要求重新验证。

门禁状态：

- `verified`：结构、页级引文、人工批准和节点归因全部通过；
- `human_review_required`：唯一未闭合项是独立人工复核；
- `invalid`：存在来源、结构、引文、归因或账本问题。

## 7. 与探索轨/确证轨的关系

知识来源验证不替代统计验证：

- 探索轨允许 `AI_HYPOTHESIS`、`SYSTEM_ADAPTATION` 和 `UNSUPPORTED`，但必须诚实标注、记录预算，产物不得改名为 OOS；
- 进入确证轨前，论文型声明必须完成人工复核，表达式节点必须无遗漏；
- 冻结确证合同必须同时携带 `knowledge_model` 与 `knowledge_context`；后者把完整 PDF 哈希 `paper_id` 绑定到项目内页级侧车路径、把 NLI `model_id` 绑定到项目内模型工件路径，并绑定两类人工复核账本的冻结账本头与审批证明；
- 确证轨仍必须使用冻结合同、冻结代码/数据/协议指纹、一次性 holdout 授权和独立 worker；
- 修改公式、窗口、方向、股票池、阈值或来源声明后，必须生成新合同、新指纹和新 run ID。

双轨技术门禁详见 `docs/dual_track_runtime_v2.md`。

## 8. 已知边界

- 本系统能够证明“某段文字确实存在于某个哈希固定的 PDF 页面”，不能自动证明论文结论真实、可复现或适用于 A 股；
- `PAPER_DERIVED` 与 `LITERATURE_SYNTHESIS` 的逻辑充分性仍需人工复核；
- 金融 NLI 是辅助分类器；只有独立测试集才能形成准确率证据，仓库内困难负样本种子不构成模型效果证明；
- 页码采用 PDF 物理页，不保证等于论文印刷页码，因此两者应同时写入 `section` 或复核备注；
- 当前人工复核是 CLI 工作流，尚未实现双人复核、角色权限或电子签名；
- 训练或微调模型不能替代页级证据、独立人工批准和样本外验证。

金融 NLI 的规则、训练数据合同和部署方式详见 `docs/finance_nli_v1.md`。

