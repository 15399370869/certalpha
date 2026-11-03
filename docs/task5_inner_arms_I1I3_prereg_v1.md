# 题五内层筛选臂 I1–I3 预注册 v1

状态：`PRE-REGISTERED / INNER-ONLY`｜冻结时刻：2026-09-30（写定后不得据运行结果修改判据）

**勘误（2026-09-30）**：依据本件执行的比较器实现存在三项缺陷——(a) 方向一致性判断未乘方向
（`direction=-1` 因子被误判 `sign_flip`）、(b) 「三折最差」判据跨折错配、(c) 三段掩码未分离且占位行比率 PH
恒等为零——据此产出的 I1–I3 结论已作废（`INVALIDATED-BY-IMPLEMENTATION-BUG`）。按**同折差**重算：
ΔIC=−0.00043 ✓、Δ超额=−0.00346 ✓、**Δ换手最坏=+0.00469 > +0.002 ✗** ⇒ 按 §6 的 J1 不通过、
依 J4 默认**保留 I1**。本件的判据、ε（`0.002 / 0.005 / 0.002`）与作用域**不变**；
缺陷定位与处置见 `task5_data/experiments/inner_arms_i1i3/INVALIDATED_v1.md`。

**第二批（2026-09-30 18:59 完成）**：修复版 `scripts/task5_select_arms_v2.py`（v1 字节未动）＋合成契约
`tests/test_inner_arms_contracts.py`（9/9，含旧实现失败对照）已仅内层重跑，同折差最差
ΔIC=−0.00425（< −0.002）、Δ超额=−0.00384（≥ −0.005）、Δ换手=−0.00485（≤ +0.002）⇒ J1 不通过 ⇒
**机械保留 I1**（详见 `task5_data/experiments/inner_arms_i1i3_v2/VERDICT_v2.md`）。
本件的判据、ε 与作用域自始至终未改。

口径：本文出现的 `0.36829` 一律为**无成本、三折、provisional development OOF**；fold1 replay DIVERGED、G16 未通过均已披露。

## 1. 目的与边界

1. 目的：在**内层折**上比较三种筛选臂 —— 现行筛选（I1）、纯官方三项筛选（I2）、精确 Top 边界（I3）—— 判定是否更换前端代理指标，逐项报告 IC、超额、换手、覆盖与**最差内层折**。
2. 边界（硬约束）：
   3.1 不读取、不引用外折（outer）结果做任何选择；已见的外折不得用于无偏比较。
   3.2 不改写任何已冻结 `selected.json`（含全局与逐折），不生成 `submission.csv`。
   3.3 不触发受控标签、holdout/final、batch5、C5、真实成本 apply、G16 apply。
   3.4 不改变既有 `fold_equal = 0.36829` 之 provisional 结论。

## 2. 设计决策

1. 三臂定义（唯一差异 = 打分规则与 Top 集边界规则，其余全部相同）：

   | 臂 | 打分规则 | Top 集边界 |
   | --- | --- | --- |
   | I1（现行） | `0.4·IC + 0.3·EX + 0.3·(1−TO) + 0.2·clip(ICIR,−3,3)/3` | 名次 ≤ floor(n/10)，并列超取 |
   | I2（纯官方三项） | `0.4·IC + 0.3·EX + 0.3·(1−TO)` | 同上 |
   | I3（精确边界） | 同 I2 | 恰好 k = floor(n/10) 行，决定性 tie-break |

2. 作用域：每个内层折的 `train_select` 窗（`nested_bounds(k)` 的 `train_select_start..end`）；三折并列报告并给出最差折。
3. 候选池与剪枝**完全复用现行口径**：底线 `|ic_mean| ≥ 0.01 且 n_days ≥ 200 且 coverage_valid ≥ 0.5`，同族 `|corr| > 0.90` 剪枝（相关性只在挖掘段计算）。三臂共用同一 `kept` 集，差异只来自打分与边界。
4. 每折取 Top-20（与 nested 现状一致），三臂同一 K。
5. 输出落点：新目录 `task5_data/experiments/inner_arms_i1i3/`，对既有产物**只读**。

## 3. 接口

1. 输入：`nested/fold{k}/factory/candidates.parquet`、`nested/fold{k}/factory/selected.json`（只读，仅取 `pruned` 名单与对照 Top-20 及 `n_after_prune` 自校验）、`split_manifest.json`。
2. 复用件：`task5_nested.nested_bounds / fold_dir`、`task5_masks.load_panel / build_training_mask`、`task5_factory.build_multifield_panel`、`certalpha.prescreen.daily_rank_ic`、`certalpha.orchestrator.compile_expression`、`task5_select.daily_top_sets`（现行边界实现，逐字复用）。
3. 产物：每折 `fold{k}_arms.json`（逐因子指标 + 三臂 Top-20 名单 + 每臂汇总）、`summary.json`、`REPORT.md`；三者均含脚本 SHA、输入 SHA、git HEAD、运行时刻。

## 4. 数学（先于运行冻结）

1. `IC_sel(f) = mean_t Spearman(v_t·d, y_{t+1})`，仅计截面票数 ≥ 30 的交易日（官方 IC 段口径），`d = direction`。
2. `EX_ann(f) = 252 · mean_t [ mean_top(t) − mean_all(t) ]`；`top(t)` = 剔涨停后名次 ≤ floor(n_t/10) 的票（I1/I2 含并列；I3 精确 k）。
3. `TO(f) = mean_t [ 1 − |Top(t) ∩ Top(t+1)| / |Top(t) ∪ Top(t+1)| ]`（官方 Jaccard 口径）。
4. 打分：`S1 = 0.4·IC_signed + 0.3·EX_ann + 0.3·(1−TO) + 0.2·clip(ICIR,−3,3)/3`，`ICIR = IC_sel / max(σ_t(IC), 1e-9)`，`σ_t(IC)` = 日度 IC 序列标准差；`S2 = 0.4·IC_signed + 0.3·EX_ann + 0.3·(1−TO)`。
5. 符号一致性（沿用现行，不放松）：`sign(IC_sel) ≠ sign(IC_mine)` ⇒ 该因子 IC 项按 0 计并标 `sign_flip`。
6. 新增诊断（本预注册新定义）：
   7.1 `OS(f) = mean_t (|Top(t)| − k_t) / k_t`：并列超取率，量化「名次 ≤ k 却入选超过 k 行」的结构偏差。
   7.2 `DE(f) = #{n_t ≥ 100} / #交易日`：有效日占比（覆盖护栏）。
   7.3 `PH = mean_t #{flag_limit_up == 0 且 close 缺失} / #{flag_limit_up == 0}`：无价占位行占比（仅披露，不参与剔除）。

## 5. 坑（预先声明）

1. 并列超取：现行 `rank().le(k)` 在并列时入选超过 k 行 ⇒ `OS > 0`；I3 修正后须同时核验 `OS ≈ 0` 与 `|Top|` 均值不塌陷，防止「靠少选票降换手」。
2. 不得只最小化换手：近乎恒定的排名可空赚 0.3 项，故必须并列报告 IC 与 EX 护栏。
3. `daily_top_sets` 保留无价占位行属官方换手段口径（误区 A10），I3 精确 k 不得顺手删除占位行。
4. 泄漏口：剪枝相关性只许在挖掘段计算；IC 段用有效标签窗；EX/TO 用 select 窗 —— 三窗不得交叉。
5. 折间以**最差折**为准，不得只报均值；三臂一律并列披露，不按数值高低择优呈现。
6. pandas 3.x 坑：`DataFrame.where(Series)` 按行索引对齐而非列 ⇒ 掩码一律 `(T,1)` 广播或列子集 + `reindex`。

## 6. 预注册验收判据（冻结）

1. `J1`（采用 I2 的必要条件，逐项取**三折最差**）：`ΔIC ≥ −0.002` 且 `ΔEX_ann ≥ −0.005` 且 `ΔTO ≤ +0.002`，其中 `Δ = I2 − I1`（IC、EX 为所选 Top-20 的均值口径）。
2. `J2`（采用 I3 的必要条件，相对 I2，同取最差折）：`J1` 成立 且 `OS_I3 ≤ 0.005` 且 `mean|Top|_I3 ≥ 0.98 · mean|Top|_I2` 且 `ΔIC ≥ −0.002` 且 `ΔEX_ann ≥ −0.005`。
3. `J3`（一票否决）：任一臂 `DE` 低于 I1 基线 2pp 以上，或 `sign_flip` 计数高于 I1，或出现非有限输出 ⇒ 该臂不采纳。
4. `J4`（默认不换）：未达上述判据时保留现行 I1；任何臂的数值优势不得作为越界依据。
5. `J5`（阶段封口）：本阶段只做**选择段比较**；若 I2/I3 达标，须另立「内层全管线复算」新候选协议（含预注册与独立授权）方可改动模型产物，本次不得直接修改。

## 7. 交付

1. `task5_data/experiments/inner_arms_i1i3/REPORT.md`：逐项报告 IC / 超额 / 换手 / 覆盖 / 最差折 + `J1–J5` 判定结论。
2. `fold{1,2,3}_arms.json` + `summary.json`：含全部输入 SHA 与脚本 SHA，可回读核销。
3. 本预注册件路径 `docs/task5_inner_arms_I1I3_prereg_v1.md`；若运行前后本件字节变化，该次运行结果作废重跑。
