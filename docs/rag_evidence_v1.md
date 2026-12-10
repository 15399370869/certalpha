# RAG 证据检索与上下文治理 v1

用户在本会话以“进行改造”批准 v1。开发采用 Explore → Plan → Implement → Commit；使用隔离副本和独立审查提交，部署前校验共享文件基线哈希。

## 范围与计划

1. `certalpha/kb_rag.py`：切块 ID 绑定文档字节版本、标题路径、字符位置；保留精确文本位置和整节上下文。兼容原 Chunk 构造及摘要二元返回值。
2. `certalpha/rag_evidence.py`：结构化检索包，独立记录检索出处、权限、范围缺失和上下文截断；文档内容及注册表、来源回填变化使索引失效。保留文献目录白名单和自产笔记隔离。
3. `certalpha/llm_adapter.py`：接入结构化包，消除统一“数值/结论可引用”授权；网络摘要与本地来源独立归属；检索不冒充引用，实际生成引用需在本轮已展示来源中。
4. `tests/test_rag_evidence_v1.py`、固定检索夹具、`scripts/evaluate_rag_evidence.py`：重复标题、内容修改、条件保留、缓存刷新、权限、实际引用及无结果回归；报告检索召回、条件保留、误召回与耗时。

不引入向量模型、重排服务或新研究试验。现有来源等级不等于逐条主张核验；本功能不授予正式理论证据、入池或认证权限。论文数字及本地实验结论必须经过既有知识模型/研究协议核验。

## 验收与回退

- 不同标题位置/字节版本具有不同 ID，定位可还原文本；同一内容可重复构建。
- 内容、注册表、回填变更在下一请求生效；构建失败不复用旧证据。
- 摘要保留可容纳的完整范围/公式/限制行；预算不足显式标记不完整，不能裁剪后冒充完整证据。
- 检索、实际引用及来源核验状态分别记录；空引用保持空，未知引用报错。
- 全部测试用合成数据，基准结果只代表固定工程夹具，不证明真实文献语义召回或因子有效性。
- 部署保存原文件和校验清单；回退仅还原本次文件，且先核对部署后的哈希，避免覆盖他人后续修改。

## 接口及运行行为

- `get_index(notes_dir, literature_only=True)` 默认用于假设生成的文献白名单；共享进程缓存最多 4 个快照，每次请求读取并哈希注册文件，内容/回填/注册表变更即重建。坏注册表、坏回填、越界路径、不可读文档显式报错。非严格 Agent 降级无本地证据，严格模式阻断；不会沿用旧证据包。
- `build_evidence_packet` 每篇文档选择一个命中节，以 `document_sha256 + chunk_id + fragments` 定位原文。字符位置针对解码后的 Markdown，不冒充 PDF 页码。证据回填仅是来源属性，不绕过既有逐主张校验。
- `build_kb_digest` 保留原 `(text, docs)` 返回接口，但 `docs` 是“检索来源”，不是“已引用”。旧缓存 ID 不再稳定，调用方应重建旧索引；无落盘索引迁移。
- Agent 的 `last_retrieved_docs`、`last_cited_docs` 分别表示展示和实际生成引用；`params.rag_evidence` 保留实际引用的本地片段和版本。未知引用明确报错；模型没有填写引用时保持空。
- 范围检查采用保守关键词识别，不等于理解或核验范围语义。声明范围完整也不能授予实证权限；不完整则标记“待补全”。本版本没有替换研究聊天独立的文献工具链、知识模型或分类记忆协议。

## 评测与已知限制

固定夹具：`tests/fixtures/rag_evidence_v1.json`，10 份合成文档、40 个正查询、10 个无答案查询。运行 `python scripts/evaluate_rag_evidence.py --output <报告路径>`；全程不调用 LLM，不读市场行情，不产生因子试验。

首次结果：保留原生产阈值时，正查询命中为 0/40，无答案判定为 10/10；阈值前排序 Top-4 为 40/40。这暴露了旧分数阈值对语料规模的依赖，**不能宣称本版提高了端到端召回率**。评测器同时报告明确分离的 oracle-hit 压缩检查：在已给定正确文档时，必需条件/公式保留率为 100%，旧 260 字前缀为 0%。后者只证明这组工程夹具上的上下文保留，不是生产检索结果。

真实库只读冒烟：331 份白名单文档、6,223 块；5 个业务查询都有返回，无关字符查询无结果。未做人工相关性标注，不能转换成 Recall 指标。单次已建索引检索约 25–41ms；冷建索引约 25s，逐次字节哈希复查约 0.68s（仅本机本次观测）。全部返回条目有范围缺项，已显式标记。

后续需要在真实库建立人工标注查询集，分库规模校准拒答阈值，并用独立查询集验证。不得为了让上述夹具变绿降低生产阈值；不将检索质量或工程修复等同于因子通过率、样本外增量或认证。

旧脚本 `python tests/test_paper_miner.py` 在 D5“笔记含验证通过标记”断言失败；在未修改的 D 盘基线重复执行得到相同失败，发生于 RAG 加载前的笔记生成检查。该遗留断言未在本任务中修改，也未计为通过。

## v1.1 检索门控、语料去重、页码与评测骨架（2026-12-02）

本节的数字均来自本机当日对 `data/` 的只读运行；检索命中仍是探索线索，`formal_claim_support=False`、`claim_validation="NOT_CHECKED"` 不变。

- **统一门控** `certalpha/rag_policy.py`：绝对下限 `0.18`、相对下限 `0.5`；中文查询强阈值 `3.0`，有 4 字逐字跨度时 `1.5`；英文/拉丁查询强阈值 `0.6`，有 5 字符逐字跨度时 `0.4`。弱命中只记录 `retrieval_confidence="weak"`，默认不进入证据包；z 分数只记录，不作为门控（垃圾查询同样能产生高 z）。`kb_rag.TfidfIndex.search` 不传阈值时改用该策略，显式传 `min_score`/`rel_floor` 时保持旧语义。
- **语料去重** `certalpha/rag_hygiene.py`：仅在索引构建时移除完全相同的块文本（保留策展卡片优先于 `papermine_original_*`）。生产白名单索引由 6,962 块降至 6,684 块（-278 块，-4.0%），文档数 338 不变；近似重复只报告、不删除。
- **页码映射** `certalpha/rag_pages.py`：从笔记头部 `**PDF**:` 字段定位 `rag_pdfs/<pdf>.pages.json`，只用规范化后的逐字文本匹配，不做模糊或比例猜测；返回 `page_number`、`page_locator` 与 `page_verified=False`。在 5,778 个 `papermine_*` 块上命中 5,617 个（97.2%）；未命中的片段保留字符偏移，不伪造页码。
- **评测骨架** `scripts/rag_eval.py`：只对 `labeled: true` 的记录计分，支持 `expected_docs: []` 的拒答用例、Recall@k、MRR、nDCG@10 与拒答准确率；`--emit-template` 只生成待人工标注的候选，不伪造标签。`certalpha_runs/rag_eval_v1/seed.jsonl` 是基于既有回归测试挑选的 5 条种子（4 正 1 负），本次 Recall@4=1.0、MRR=1.0、nDCG@10=1.0、拒答=1/1；该结果只证明这 5 条种子在当前语料上可复现，不构成独立人工标注基准或泛化证据。
- **孤儿 sidecar**：`python -m certalpha.rag_hygiene --root <data>` 默认 dry-run，报告 92 个 `.pages.json` + 92 个 `.method_spec.json` 可移入 `_orphan_trash/<timestamp>/`；本次未执行 `--apply`，未删除任何文件。

已知限制：阈值仍会随语料规模漂移，扩库后须用本模块的探针与标注集重校准；页码依赖 sidecar 质量与文本完全一致，图表/公式页可能未命中；去重只处理完全重复。

## v1.2 文档摘要、同义词/RRF 与检索日志（2026-12-02）

- **文档摘要** `certalpha/rag_summary.py`：按文档汇总标题、章节与条件/局限/证据级行，生成 700 字以内的抽取式摘要；不调用模型、不改写原文。摘要进入独立索引，仅用于提升文档候选，不进入主证据索引，也不会被当作原文片段引用。生产白名单 336 份文档有摘要，平均 460 字；`INDEX.md`/`README.md` 不作为摘要源。
- **同义词与 RRF** `certalpha/rag_fusion.py`：使用一份小而可审计的双向金融词表（动量/momentum、风险中性/risk neutral、幸存者偏差/survivorship bias 等）生成最多 4 个查询变体，用 RRF 合并。**原始查询排名被完整保留**，扩展与摘要只追加原始查询未覆盖的文档；扩展命中的证据置信度最高记为 `weak`，摘要补入的文档同样只作弱线索。`build_context` 与 `build_kb_digest` 已启用融合；严格证据包默认不启用，可用 `fusion=True` 显式开启。
- **检索日志** `certalpha/rag_log.py`：仅当 `CERTALPHA_RAG_LOG` 指向文件时启用；默认只写查询 SHA-256、语料/策略版本、耗时、top 文档与分数，不写原文片段；设置 `CERTALPHA_RAG_LOG_QUERY=1` 才记录原始查询。写日志失败不影响检索。
- **回归**：RAG 相关 11 个 pytest 模块 168 passed；`tests/test_kb_rag.py` 18/18 PASS。5 条种子集在关闭/开启融合时均为 Recall@4=1.0、MRR=1.0、nDCG@10=1.0、拒答 1/1；这只说明融合没有破坏原有排序，**不构成融合提升召回的证据**。

仍待后续：逐条 claim 表、摘要质量的人工评估、同义词表扩充。claim 表涉及逐条主张核验，未在本轮擅自放开。

## v1.3 近似重复报告与检索运维报告（2026-12-02）

- **近似重复** `certalpha/rag_hygiene.near_duplicate_pairs`：对每篇文档取规范化后的字符 5-gram，按内容哈希采样最多 256 个 shingle，计算近似 Jaccard；**只报告，不删除、不自动合并**。生产白名单 338 篇文档共比较 10,727 对；阈值 0.85 时报告 1 对（`papermine_2020-09-10_Is_Factor_Momentum...` 与 `papermine_original_05b62...`，0.9542），阈值 0.5 时报告 2 对。采样值明确标注 `sampled=true`，不是精确全量 Jaccard。
- **运维报告** `scripts/rag_ops_report.py`：只读组合语料清单、索引/去重统计、摘要统计、近似重复与检索日志分析，输出 JSON；生产本次快照为 90 个 PDF（80 个唯一 SHA、8 个重复组）、338 篇白名单文档、6,684 个块、336 篇摘要。报告样例在 `certalpha_runs/rag_ops_v1/report.json`。
- **日志分析** `certalpha/rag_log.analyze_logs`：统计记录数、零结果率、耗时 mean/p50/p95/max、top 文档、零结果查询哈希与时间范围；不读取原文，不触发检索。
- **回归**：RAG 相关 12 个 pytest 模块 **171 passed**；`tests/test_kb_rag.py` 仍为 18/18。

已知限制：近似重复使用采样，边界样本可能漏报或低估；不自动合并任何文档，是否合并需人工确认；日志分析只对已启用 `CERTALPHA_RAG_LOG` 的查询有效。

## v1.4 只读候选主张表（2026-12-02）

- **实现** `certalpha/rag_claims.py`：从证据包的 `fragments` 按句子切分，保留逐字 `quote`、文档字符偏移 `quote_offsets`、页码（可空）、章节、检索分数与来源等级。每条 `claim_id` 由文档 SHA + 偏移 + 规范化文本哈希生成，文本变化即变 ID。
- **治理边界**：所有行固定 `claim_validation=NOT_CHECKED`、`entailment_label=NOT_CHECKED`、`human_review_status=PENDING`、`formal_claim_support=False`、`knowledge_claim_ready=False`。`pdf_sha256` 留空（证据包只有 Markdown 文档哈希，不能冒充 PDF 哈希），缺页码写入 `blocking_reasons`，不做猜测。
- **抽取质量**：过滤发布日期/作者/PDF/模型/数据等元数据行、短横线片段、`[摘要级]`转述与 `★` 笔记脚手架；每篇最多 8 条，避免单篇占满。真实查询“低波动异象 因子失效”得到 9 条候选（风险提示、度量指标、因子海选、实证结论等）。
- **接口**：`build_claim_table(packet)`、`render_claim_table(table)`、`scripts/rag_claims.py --query ... [--json] [--out]`。本表是 `knowledge_model` 的**候选输入**，不是已通过 `validate_claim` 的正式 claim：后者还要求 PDF 页码/page store、`financial_nli`、人工批准等硬条件。
- **回归**：RAG 相关 13 个 pytest 模块 **179 passed**；`tests/test_kb_rag.py` 仍为 18/18。

已知限制：句子切分与角色识别是规则法，可能把笔记评论当成实证主张；页码未定位的行不能直接进入知识模型；未做蕴含判断、未写 claim review ledger、未自动提升任何主张。

## v1.5 Cross-Encoder NLI 只读冲突审计（2026-12-02）

- **后端** `certalpha/rag_conflicts.py`：使用 `transformers` 直接加载三分类 cross-encoder（默认 `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`，支持中文；也接受 `--model` 指向本地目录或你给出的英文模型）。严格校验模型必须只有 `entailment/neutral/contradiction` 三标签；标签缺失或数量不符直接 `NLIUnavailable`，不猜测、不把关键词规则伪装成 NLI。
- **审计范围**：从候选主张表取句，默认只比较**不同文档**的 claim；双向打分，取两个方向的最高矛盾概率；`max_pairs` 截断并显式标记。输出包含双方 `claim_id`、逐字 quote、offsets、页码、模型 fingerprint、逐方向分数。
- **只读边界**：每条 finding 固定 `review_required=True`、`retrieval_action="NONE"`；报告 `corpus_mutation=False`、`retrieval_rerank=False`、`formal_claim_support=False`。不删除、不降权、不改写、不重排检索结果，也不进入 `validate_claim`。
- **误报隔离**：真实查询暴露“风险提示=因子可能失效”与“样本内因子有效”会被 NLI 判成矛盾。此类 `FAILURE_CONDITION` 对 `EMPIRICAL_RESULT/METHOD_SPECIFICATION/DATA_SCOPE/OTHER` 的 pair 单独归为 `CONDITIONAL_CAVEAT`，不计入 `contradiction_count`，但仍保留在 `conditional_caveats` 供人工复核。
- **真实运行**：查询“低波动异象 因子失效”，top-k=6、9 条候选、20 个 pair（截断）；直接矛盾 **0**，条件性风险 **4**；模型 fingerprint 为本地 `certalpha_runs/rag_nli_model`。样例见 `certalpha_runs/rag_ops_v1/conflicts_sample.json`。
- **接口**：`CrossEncoderNLI`、`audit_conflicts(packet, scorer, ...)`、`render_conflict_report(report)`；CLI `python scripts/rag_conflicts.py --query ... --model <本地目录> [--json] [--out]`。依赖为可选：`transformers`、`torch`、`sentencepiece`（本机已安装 `transformers 4.57.6`、`torch 2.14.1+cpu`、`sentencepiece 0.2.3`）。
- **回归**：RAG 相关 14 个 pytest 模块 **187 passed**；`tests/test_kb_rag.py` 仍为 18/18。

已知限制：通用多语言 NLI 未在金融语料上微调，`CONDITIONAL_CAVEAT` 规则是启发式而非事实裁决；当前只做小规模 top-k 配对，未做全语料两两扫描；模型权重是本地运行缓存，已加入 `.gitignore`，不随代码交付。
