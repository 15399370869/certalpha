# FactorLab 双层搜索器 · 预注册收编（D4 材料用）

- 裁定：**用户裁定+2026-10-09 — 选项 A「如实收编」**（原文见 `docs/裁定台账_D3并行启动_20261008.md` 同日章节）
- 口径声明：本页为**预注册主结果**。协议 `factor_lab_protocol_v1.json` v1.1 于首跑前冻结
  （sha16 `9bea2fb91f01aab2`），select 硬门阈值未在看到结果后做任何修改（无 post-hoc 改门）。
  `inner_alpha_min=10` 未达，如实标注。D2/D3 冻结件零改动（lab 首尾哈希守卫通过）。
- 数字来源：全部程序化回读自落盘工件（见文末哈希清单）；与裁定原文中的"48"不一致处以账本
  实数为准——**mine 过闸实数 61**（"48"为口头误报，裁定原文保留不改）。

---

## 1. 预注册主结果

> **严格 select 硬门（协议 §7）下：mine 过闸 61 → select 过闸 2，且 2 条为同一因子的
> raw/rank 双形态 → 实质独立新 Alpha 1 个。inner_alpha_min=10 未达（最大单折 2）。**

分折明细（promote `PROMOTE_DONE`，`select_runs=1`，wall 483s）：

| fold | mine 过闸 | select 过闸 | Pareto 前沿 | 晋级 | 警告 |
|---|---|---|---|---|---|
| 1 | 14 | 0 | — | 0 | select 零过闸 |
| 2 | 15 | 2 | 2 | 2 | 过闸 2 < inner_alpha_min 10 |
| 3 | 17 | 0 | — | 0 | select 零过闸 |
| 4 | 15 | 0 | — | 0 | select 零过闸 |
| 合计 | **61** | **2** | 2 | **2（实质 1）** | — |

晋级明细（实质同一表达式）：

- F000159 `-((ts_mean(close, 10) / (ts_std(close, 10) + 1e-9)))`，select IC 0.0534，换手 0.365
- F000178 `-((rank((ts_mean(close, 10) / (ts_std(close, 10) + 1e-9)))))` —— rank 为单调变换，
  逐日截面排序与 F000159 完全一致（IC/换手数值全同），非独立 Alpha。

### select 死因解剖（61 候选，可多门并中）

| 硬门 | 阵亡数 | 实测分布（全 61） |
|---|---|---|
| worst_subsample ≥ −0.01 | **56** | min −0.249 / p25 −0.118 / 中位 **−0.072** / max +0.026 |
| turnover ≤ 0.60 | 3 | 中位 0.420（仅 1 条略超 0.607） |
| max&#124;corr vs incumbent&#124; < 0.80 | 2 | 中位 0.310，max 0.829 |
| pos_month ≥ 0.55 | 0 | min 0.600，全体过 |
| Top20 Jaccard < 0.70 | 0 | max 0.620，全体过 |
| complexity ≤ 8 | 0 | 门在静态检查已先行拦截 |

结论口径：**门槛杀伤几乎全部来自"最差单月/最差波动状态 IC ≥ −0.01"这一条**——在 9–24 个月
的 select 窗口（fold1 9.2 / fold2 14.0 / fold3 19.0 / fold4 23.8 个月，账本 `select_window`
回读；各折 select 均终止于 train_end ≤ 2022-12-31，未触碰 OOF/holdout 边界）里要求不存在任何
IC < −0.01 的月份或状态，中位候选的最差月份为 −0.072，故近乎全员否决。这是预注册时冻结的
阈值，按裁定 A 不做事后放宽。

## 2. 搜索纪律与效率（success_report，sha16 `02a3072380968cc5`）

- 候选总数 **480**（每折：冷启动 40 + 8 批×10）；状态分布（ledger 回读）：
  mine_passed 61 / mine_rejected 236 / static_rejected 176 / **lookahead_rejected 7**
- `lookahead_violations=0`（7 个前视嫌疑在 certify 静态阶段即拦截，未进入度量）、
  `outer_holdout_reads=0`、`frozen_discipline_ok=true`
- **搜索效率双口径（如实并列）**：
  - 成功报告口径（以通过静态检查的候选为分母）：冷启动 **20/144 = 13.89%** vs
    搜索 **41/153 = 26.8%** → 搜索胜（协议 success_criteria 判据用此口径，判 true）
  - 全预算口径（按全部 attempt）：冷启动 **20/160 = 12.50%** vs 搜索 **41/320 = 12.81%**
    → 基本持平（差 0.3pp）；差额主因搜索段静态拒绝占比高（167/320 vs 冷启动 16/160）
- 分批衰减（全预算口径）：batch1 47.5% → batch2 32.5% → batch3–8 落入 0–7.5%（b6 为 0）
  —— Bandit/TPE 在前两批命中好区后迅速饱和，与"D2 池同源空间可挖掘余量有限"的审计结论一致。

## 3. 审计层并列结果（四项选择偏差修复，audit_report sha16 `a2cd852ba3d09b90`）

对 D2 已选池（每折 120 候选，非 FactorLab 480）执行，四折全 DONE（wall 6003s）：

- **复刻断言四折全 True**（gates 112/115/113/114 → prune 89/90/89/91 → top20 逐字一致）——
  审计基准成立，后述旗标均在"选择未被篡改"前提下给出
- 池级多重检验（每折 120）：FDR 通过 111/117/115/117；FWER 通过 96/110/110/110；
  **block-bootstrap 95%CI 仅 3/4/3/4 通过**（极严口径，如实报告）
- 对选中 top20 的旗标（每折）：**FDR 旗标 0**（选择不虚）；**bootstrap 旗标 20/20**；
  跨族高相关对 0；Top20 Jaccard>0.70 旗标 0；**条件 IC 冗余旗标 20/18/20/18**（控住集成后
  同池 top20 互相高度相似）；最差子期符号翻转旗标 0

两层互证：审计的"池内冗余 + 尾部不稳"与 select 门下 61→2 的近乎全灭是同一图景的独立观测。

## 4. 运行与失败记录（透明性）

- 链终态：`AUDIT2_EXIT=0` / `LAB_EXIT=0` / `PROMOTE2_EXIT=0`（`scripts/lab_chain.status`）
- promote 前 3 次失败根因（均已修复，日志留存 `fl_v1/logs/promote_run_v*_fail.log`）：
  ① 协议键名 `complexity_max`→实键 `max_ops_complexity`；② `_tee()` 签名不收 `flush`；
  ③ Pareto 回填 `id_rank` 对未过闸候选 KeyError（`.get(id, -1)`）
- select 单跑纪律：失败跑曾**计算** select 度量但未落盘、无回灌对象（搜索 20:47 已冻结，
  不存在可回灌的搜索端）；对外唯一持久化的 select 结果为 23:04 起的成功跑，
  `promotion_manifest.select_runs=1`
- audit 前 2 次失败根因：① 全长掩码套 q0:q1 窗口切片；② `sel` 无 `family` 列
  （均记录于 `alpha_audit/audit_rerun.log` 与台账）

## 5. 产物哈希清单（sha256 前 16 位）

| 工件 | sha16 | 字节 |
|---|---|---|
| profiles/pku_certalpha/factor_lab_protocol_v1.json | `9bea2fb91f01aab2` | 5,790 |
| fl_v1/candidate_ledger.jsonl | `1c627fc02f088ec0` | 649,761 |
| fl_v1/decision_trace.jsonl | `f24fa77924395896` | 63,073 |
| fl_v1/mine_metrics.parquet | `94d2c9aa37f2ba27` | 52,869 |
| fl_v1/success_report.json | `02a3072380968cc5` | 306 |
| fl_v1/select_metrics.parquet | `cd759f9dc0427227` | 26,539 |
| fl_v1/pareto_frontier.csv | `9e44736a3f92b79f` | 1,309 |
| fl_v1/promotion_manifest.json | `b4c261e20f7bf42a` | 1,469 |
| alpha_audit/audit_report.json | `a2cd852ba3d09b90` | 2,904 |
| alpha_audit/audit_manifest.json（内含 25 件+四折池哈希） | `4ad8e1ae311a1e48` | 1,408 |

路径根：`certalpha_runs/pku_factor_lab/` 与 `certalpha_runs/pku_ml/pku_oof_v1/alpha_audit/`（仓库
`D:\Quantity Finance\ai挖掘因子\certalpha`）。

## 6. D4 材料引用口径（一句话版）

> 双层因子搜索器（Contextual Thompson Sampling 选臂 + 离散 TPE 调参，时间隔离铁律）
> 在预注册预算内（4 折×120，共 480 候选）完成搜索：0 前视违规、0 外折/holdout 读取；
> 通过静态前视检查的候选中，搜索段过闸率 26.8% 为冷启动基线 13.9% 的约 2 倍（全预算口径
> 12.8% vs 12.5% 持平），但**预注册 select 硬门下 61 个 mine 过闸仅 2 个晋级（实质 1 个
> 独立因子），inner_alpha_min=10 未达**；并行四项审计对 D2 已选池复刻全通过，
> 给出"选择不虚（FDR 旗标 0）但池内冗余高（条件 IC 旗标 18–20/20）、尾部稳健性弱
> （bootstrap 旗标 20/20）"的结论。两层结果一致指向：当前量价候选空间在严格稳健性门下
> 新增独立 Alpha 的边际有限。
