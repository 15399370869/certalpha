# factor_verdict_v1 证据源映射（步骤 1/5 · 2026-10-16）

**纪律声明**：本步全程只读元数据/台账/登记/代码语义，**未计算终检窗口（2023-09 起）的任何指标**。
数据加载可行性验证留待步骤 3 第一动作（探索段内执行）。

## 1. G6 结果：终检窗口消耗登记（关键事实）

查询 `.holdout_seals/holdout_consumption_registry.json` + `holdout_regime_migrations.json`：

| 键 | 首次消耗 | 协议 | 状态 |
|---|---|---|---|
| `d9743dc9…\|2024-06-03` | 2026-09-07 13:07 | `bf107335d4562d3d` | **已废止**（MIG001 迁移，属旧协议） |
| `1d906d0c…\|2023-09-01` | 2026-09-08 21:58 | `5c61d080583e65d8` | regime **MIG001**，holdout_end **2026-09-04** |

MIG001 原文：「时间轴切割: 挖掘段硬性截断 2015-01~2023-08, 确认段 2023-09~2026-09; 旧消耗段 2024-06-03 属已废止协议」。

**推论**：拟用终检窗 `2023-09-01 → 2026-09-04` **已被消耗**；且 confirm 成功因子的
`holdout_ic=0.04342` 已于 2026-09-05 算出并可见（`ppt_confirm_detail.json`）。
→ 「预注册首次独立终检」的独立性已不成立，**须裁定**（见 §6 裁定一）。数据止于 2026-09-04，
不存在现成的未看窗口。

## 2. 候选因子身份（confirm 唯一通过件）

| 字段 | 值 |
|---|---|
| runId | `ws_20260905_133856_516f5b`（kind=confirm, status=success, demo=false） |
| 名称 | `复合跨风格_R24x池A_v3`（family=combination，11 个子式等权复合） |
| 表达式 | 完整 expression 见 `certalpha_runs/workspace/history.jsonl` 该行（rank/ts_mean/corr/total_mv 等 11 段） |
| 协议 | `confirmation_cn_equity_akshare` v2.4，protocol_hash `a815230a05da85ce` |
| 探索段指标 | rankic 0.06117 / icir 0.8085 / coverage 0.818 / dsr 1.0 / pbo 0.269 |
| sharpe | history=3.174 vs ppt_confirm_detail=2.734 → **口径不一致，步骤 2 冻结前须核对来源** |

## 3. 尝试范围（FDR/DSR 分母原料）

- **台账 = `certalpha_runs/workspace/history.jsonl` 247 行**：
  kind: prescreen 188 / confirm 43 / ai_generate 12 / revise 4；
  status: rejected 165 / success 34 / failed 22 / duplicate 20 / needs_revision 5 / proposed 1。
  含 runId、factor（表达式）、metrics、protocol_hash、时间戳——满足「含失败及未入选尝试」。
- **`trial_ledger.py` API**：`read_count / read_events / prior_trials_for / read_icir_series /
  current_manifest_hashes`——DSR 的 n_trials 与 σ_SR（ICIR 横截面）来源。
- 步骤 2 核对项：history 247 与 trial_ledger 计数一致性（不一致 → 多重检验类按 G7 证据不足）。

## 4. 六类映射表

| 类 | 现成源（模块/工件） | 缺口 | 状态 | 估时 |
|---|---|---|---|---|
| 统计 | `prescreen.daily_rank_ic`（终检段 RankIC 序列）；引擎 `_hac_se`+`benjamini_hochberg`；`independent_replay.evaluate_expression`（逐候选算 p） | 逐候选终检 p 的批量执行 | ⚠ 适配 | 0.5–1h |
| 经济 | `orchestrator.tail_portfolio_metrics`（TOP-N 尾部、T+1 开盘成交、单边 0.155%、cost_scope 枚举）；`execution_metrics.return_series/net_rets`；`cost.apply_costs`；`execution_core._fill_price/_participation_cap` | **多空两腿组合未有现成组装件**（现成是单多头尾部） | ⚠ 链有件缺组装 | 1–1.5h |
| 稳健 | `fullcheck.walk_forward_ic(n_segments=4)`（连续子段）；`param_family.build_param_family_returns`+`spec_grid_report`（参数档）；`industry_pit.py`+`data/shufe_raw/_dicts/STK_INDUSTRYCLASS.txt`+面板 `total_mv`（行业/市值维度原料） | **分组 RankIC 计算器需新写**（~60 行+测试） | ⚠ 新写小件 | 1–1.5h |
| 前视 | `lookahead_v2`（panel_hash/npz/列校验）；`wind_loader._asof_ffill/universe_mask_from_events`（as-of 可用性）；`field_semantics` | **已知前视阳性对照需构造**（`make_synthetic_panel`+故意泄漏因子，同版本必须抓到） | ⚠ 构造对照 | 0.5–1h |
| 可复现 | `independent_replay`（raw_to_panels→evaluate_expression→independent_metrics，sha256 verify，`compare_panels` 逐日对齐）；`.venv` 锁定 | 干净环境重跑入口组装+机时未测 | ⚠ 适配+机时 | 0.5–1h |
| 多重检验 | `fullcheck.deflated_sharpe`（引擎已复用）；`trial_ledger.read_icir_series`（σ_SR≥5）；history 247 全集 | 台账闭合核对（§3） | ⚠ 核对 | 0.5h |

**首动作待验**：`wind_loader.wind_available()` / `load_price_bundle` 数据锚是否本机可读（步骤 3 第一件事，探索段内）。

## 5. 与估时基线对照

步骤 1 实际 ≈1h。原「顺利 4–6h」维持：经济链组件齐（R1 从「可能翻倍」降为「缺多空组装，可控」），
新增两个小写件（分组 IC、多空两腿）各 0.5–1h，总盘子仍 4–6h 区间上沿。

## 6. 待裁定项（阻塞步骤 2 活动冻结）

**裁定一：终检窗口已消耗（§1）怎么处理？**
- A（推荐）：如实登记重审——活动快照记 `holdout_consumed=true` + 前协议 `5c61d080…` + 已见
  `holdout_ic=0.04342`；三态照出，全部产出标注「已消耗窗口上的重审，非预注册首次终检」，不作独立性声称。
- B：拉新行情至 2026-10+，用 2026-09-04 之后新段作真正未看终检（+0.5–1 天：取数、验证、期间冻结不看）。
- C：A 先出结论，B 作后续增强。

**裁定二：FDR 候选全集口径（方案原文「必须包含失败及未入选尝试」如何操作化，OP-10）？**
- A（推荐）：宽口径 = 台账 247 全部尝试逐条算终检 p；表达式缺失/不可复算的条目记 p=1 并入分母（保守）。
- B：中口径 = 有表达式的尝试子集（prescreen 188+confirm 43 中可复算者），缺表达式同样 p=1。
- C：只用送检 1 条——与方案「包含失败尝试」直接冲突，不推荐。

## 7. 本步产出

- 本文档：`docs/evidence/factor_verdict_v1/evidence_map_v1.md`
- 进度日志：scratch `factor_verdict_v1_PROGRESS.md`（步骤 1 ✓）
