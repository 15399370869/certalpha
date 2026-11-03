# CertAlpha 闭环研究工作流 — 操作手册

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
