# CertAlpha 闭环研究工作流 — 操作手册

## 2026-12-13 起适用的研究规则

经济假设 → 因子生成 → 历史检验 → 模拟交易 → 业绩归因 → 失败原因研究 → 反证检验 → 因子迭代 → 独立样本验证。

1. 生成前登记经济机制、预期方向、可推翻它的结果、可见时点、样本、比较基准、主要指标、费用和试验预算。留存失败与中断记录。每种变体用版本和父子关系追踪。
2. 开发模拟记录真实信号时间、订单、未成交、持仓、费用与企业行为。归因先核对账本，再分别检查信号预测、组合暴露、执行偏差和成本。成功样本也做反证。资料不全时暂停结论，证据不足时延长观察。
3. 将事后解释写成待检验假设，事先确定对照、方向和判据。比较同窗口、同口径且只改变一个关键条件的版本。新版本从登记和历史检验重新开始，单独冻结后才可申请独立终验。
4. 双层隔离协议自本日起取消。旧 Ridge v2 只保留历史核验，不参与当前完成度、确证引用或新证书。保留数据时点、标签到期、试验记录、样本使用记录和独立终验。已看过的数据不会因协议变更恢复独立性。终验信息不得回流给同次搜索。
5. 同花顺可作为唯一行情快照来源。记录 `hithink_only`，核对当日原始快照、证券身份、逐股日线、前收盘价和交易状态。双来源齐备时仍核对两方，缺损回执或相互冲突时不得降格放行。来源资格只解决行情准入，仍须满足冻结账户所需的历史价格、复权、公司行动、结算和信号时间验证。不得补做已错过的交易，旧拒绝凭证不会自动晋级。

以上描述研究操作和验收要求。程序已实现本次来源准入和双层隔离停用。其余环节须逐项查验原始记录，不能据此认定九步已自动连通。

## 较早的预筛操作说明

下文保留早期操作示例。旧数据、阈值和快照假设仅适用于对应的历史流程，当前执行以账户合同和活动证据注册表为准。

> 版本: 2026-09-03 | 服务: http://127.0.0.1:8600 | 数据: HS300/ZZ500 后复权快照

## 工作流总览

```
① 论文爬取 → ② AI 提出假设 → ③ 验证因子(预筛) → ④ 优化意见 → ⑤ 复测迭代
      ↑                                                              │
      └────────────── 知识卡片/故障库自动沉淀 ←──────────────────────┘
```

## ① 论文爬取（RAG 知识库建设）

| 步骤 | 端点/工具 | 细节 |
|------|----------|------|
| 检索 | arXiv API (export.arxiv.org) | 多查询词去重; 限流时 sleep 60s 重试 |
| 下载 | arxiv.org/pdf 直链 | 命名 `arxiv_<id>.pdf` → data/rag_pdfs/; 请求间隔防 SSL 中断 |
| 摄入 | `_batch_ingest.py` | pymupdf 直读提取 → `papermine_*.md` 笔记(含 **PDF**: 字段) → 注册 kb_corpus.json |
| 摘要 | POST /api/workspace/rag/summarize | doc 须含 .md 后缀; LLM 中文摘要+分节 outline 缓存 |
| 精读 | reading_notes_*.md | 按 paper-deep-reading 四模式; 评级 A+/A/B/C 写入笔记 |
| 收录验证 | GET /api/workspace/rag/articles | 检查 pdf/hasSummary 字段覆盖 |

**当前库状态**: 196 篇 / 152 篇 PDF 原件 / 196 篇摘要全覆盖

## ② AI 提出假设（对话驱动）

```
POST /api/workspace/chat  {"message": "..."}
→ 返回 {id: "chat_YYYYMMDD_xxxxxx", status: "running"}
→ 轮询 GET /api/workspace/chat/{id} 直到 status=done
```

细节：
- chat 自动注入 RAG profile（家族统计+样本因子+经验教训+设计原则）
- 要求 AI 输出: 表达式(白名单语法) + 论文依据 + 数学/经济/金融三层原理
- AI 会主动询问因子命名 → 命名后进入预筛
- 模型链自动回退（glm-5.3-flash → deepseek-v4-flash）

## ③ 验证因子（预筛 prescreen，分钟级）

```
POST /api/workspace/runs
{"kind":"prescreen","factor":{"expression","name","universe","hypothesis"}}
→ {runId: "ws_YYYYMMDD_HHMMSS_xxxxxx", status:"running"}
→ 轮询 GET /api/workspace/runs/{runId}
```

闸门（不降标准）：
- |RankIC| ≥ 0.02 且 ICIR ≥ 0.3
- 数据: 本地 HS300 快照 285 股 × 2097 日 (2018-01→2026-08), next_open 口径
- 输出: metrics(rankic/icir/turnover/coverage/cs_autocorr) + ast_hash + protocol_hash + n_trials

**universe 切换注意**: static 快照恒用 HS300；测 ZZ500/ZZ1000 须加 `"data_source":"wind","universe":"zz500"`（走 data_wind/ Wind 日线世界，用户裁定 2026-09-13 禁 akshare）

## ④ 优化意见（结构化诊断）

```
GET /api/workspace/runs/{runId}/advice
```

返回：
- `summary` — 运行配置+指标表+拒绝原因
- `advices[]` — 可执行建议, 每条带 `kind:"rerun"` + 预填 factor（一键复测）
- `principle` — 经济原理回显
- 典型建议: 拉长窗口降噪 / 切中小盘池 / 参数敏感性扫描 / 换家族合成

## ⑤ 复测迭代

- 按 advice 修改表达式/池/窗口 → 重新提交 ③
- 通过预筛后 → `kind:"confirm"` 严格确认（前视检测/DSR/PBO/holdout 封存）
- 每轮 n_trials 自动累计（当前 1878），DSR 惩罚随试验数递增

## 实验记忆查阅

复用历史结论前，先核对股票池、数据区间、控制变量、成本协议和中止原因。重复登记不增加独立样本数。知识库中的自产记录只供追溯，不替代原始账本。

| 记录日期 | 带条件的实验观察 | 可回查的内容 |
|---|---|---|
| 2026-12-12 | [market_resid(60) 与 market_resid(80) 的条件残差和换手匹配](research_memory/market_resid_20261212.md) | [四项实验与首次登记的对应关系、成本参数和证据指纹](research_memory/market_resid_20261212.json)。两项止于预筛，两项因 603185 非整股处置缺证而中断。网站知识卡片可搜索 `market_resid`。 |

## 自动沉淀（每轮运行后台完成）

| 机制 | 位置 | 作用 |
|------|------|------|
| 知识卡片 | data/knowledge_cards/ | 按 ast_hash 聚合全史（非报告搬运） |
| 自动学习 | learning_*.md → RAG | 成功/失败经验入知识库 |
| 故障库 | data/incidents/<YYYY-MM>/ | 失败自动归档 #标签, 按月统计 |
| 历史 | history.jsonl | 状态分布: success/rejected/failed/duplicate |
| profile 更新 | update_and_render | 家族统计注入下轮生成 prompt |

## 迭代经验（本轮实测）

1. **纯价格动量在 HS300 已失效**: 波动率调整(20日/60日) RankIC 仅 0.002 — 大盘信号充分挖掘
2. **量价背离家族最接近闸门**: vp_diverge IC=0.0177 (差 0.0023), 但 ICIR=0.136 仍不足
3. **简单合成不如单强因子**: mom_vp_combo (动量+量价) IC=0.0022 — 弱信号合成互相稀释
4. **下一步方向**: ① vp_diverge 拉长平滑窗口/换 corr 对象(rank(volume) vs amount) ② zz500 池重测 ③ 事件家族(涨停后反转)

## 快速命令参考

```bash
# 提交预筛
curl -X POST http://127.0.0.1:8600/api/workspace/runs \
  -H "Content-Type: application/json" -H "Origin: http://127.0.0.1:8600" \
  -d '{"kind":"prescreen","factor":{"expression":"rank(-volume/ts_mean(volume,20))","name":"vol_rev"}}'

# 查结果
curl http://127.0.0.1:8600/api/workspace/runs/{runId}

# 取优化建议
curl http://127.0.0.1:8600/api/workspace/runs/{runId}/advice

# 严格确认(通过预筛后)
curl -X POST http://127.0.0.1:8600/api/workspace/runs \
  -d '{"kind":"confirm","factor":{"expression":"...","name":"..."}}'
```
