# 融合阶段预注册 v1.2（R18 执行定义勘误，2026-09-24）

状态: **已冻结**。本版仅关闭 v1.1 的两处执行层未定义项（inner folds 无单一事实源、§2.2/§2.1/平分规则的逐折语义含糊），**不改变任何已裁定的数值阈值、模型枚举、C01–C12 参数或 λ 网格**。
前置版本: `FUSION_PREREG_v1.1.md`（SHA256 `5a2824ada00b57c5798bd94c39ce1a2e8ffbc747fe19b3b57b87fa9896c9d1ff`，原样保留，不覆盖）；`FUSION_PREREG_v1.0.md`（`c9d5c18b…dd03`，留档）。
协议 diff: `task5_data/fusion/FUSION_PREREG_v1.1_to_v1.2.diff.md`。
本版修订动因: 阶段 0 纪律要求——任何进入唯一 A8-4 replay 批的语义必须先于运行钉死，不得留给执行时解释。

---

## §2.0 ML_INNER_FOLDS_V2（变更 A，新增节：inner folds 的单一事实源）

实现：`certalpha/fusion_splits.py`（纯函数，无文件系统/标签依赖）；manifest 生成器与校验器共用同一代码路径；消费者（§2.1 聚类、§2.2 边际选择、§2.3 代表、§2.4 C01–C12、outer refit）**必须绑定同一 `manifest_sha256`，禁止各自重推边界**。

对每个外折 k：
1. 取当前 outer fold 的**训练区间** `[outer_train_start, outer_train_end]`（交易日实算，来自 `nested_bounds(k)`，日历 = 面板时间轴）；
2. 训练区间**前 60%**（`int(n·0.60)`，与 nested 现行同法）为 mining 段——候选表达式只在此段产生；
3. **后 40%** 按交易日连续等分为 I1、I2、I3；不能整除时余数日**归后段**（确定性：`base+1` 给末尾 rem 块）；
4. 三个 inner validation **两两不重叠**、按时间递增、全部位于训练区间内；
5. 每个 inner fold 用 **expanding fit**：`fit_start = outer_train_start`（训练段首日）；
6. **`fit_end = cal[pos(val_start) − (EMB+1)]`**，EMB=2，即 val_start 前第 3 个交易日为 fit 末日——中间隔着 EMB 个交易日的标签隔离带（收益窗右删失保护，与 task5_folds/nested 现行语义一致）；
7. 每个 inner validation ≥ **60** 个交易日；每个 fit ≥ **200** 交易日；不满足即 `InnerFoldError` **fail closed**，禁止静默降配；
8. 所有日期取自当前 outer fold 训练区间及其所属交易日历；
9. **禁止**使用当前 outer validation 或更晚日期（含 final-val/holdout 任何日期）；manifest 校验时以 `forbidden_dates` 显式复核。

```
Outer fold k training:
  [mining........................][I1][I2][I3]
                                  ↑   ↑   ↑
                             expanding fit (fit_end = val_start − EMB − 1)
```

**生产可行性（09-24 真实日历只读实测，不落盘）**：OF1 训练 730 日 → I1/I2/I3 = 97/97/98 日；OF2 973 日 → 130/130/130；OF3 1215 日 → 162/162/162。三折全部满足 ≥60 日下限。

**manifest 契约**：`schema_version="ml-inner-folds-v2"`，字段含 outer_fold、训练边界、mining 边界、每折 `fit_start/fit_end/val_start/val_end/n_fit_days/n_val_days/val_positions`、params、`calendar_sha256`、`parent_boundary_sha256`、`manifest_sha256`。同输入重复生成 SHA 必须一致；日历或边界任何变化必须改变 SHA；校验器重放全部边界断言（重叠/越界/EMB/位置↔文本一致性/禁区日期），任何篡改或未同步改写一律拒绝。

**产物路径（第四批启动时每折一份，写后不可覆盖）**：
```
task5_data/nested/batches/<batch>/fold1/fusion_inner/inner_fold_manifest.json
task5_data/nested/batches/<batch>/fold2/fusion_inner/inner_fold_manifest.json
task5_data/nested/batches/<batch>/fold3/fusion_inner/inner_fold_manifest.json
```

## §2.1 补充（变更 C，共同日期定义）

`n_common_days >= 200` 在**当前 outer fold 的 I1 ∪ I2 ∪ I3 交易日并集**上计算。**禁止跨 outer fold 合并日期**。若当前折 I1–I3 合计仍不足 200 个可比较日：该因子对判 `status = insufficient_evidence`——**既不得判重复，也不得判明确不重复**（不进入冗余边，也不享受"已通过冗余检验"待遇；其去留只能在 §2.2 台账中按证据不足记录处置）。

## §2.2 修正（变更 B，"≥2/3 外折"逐折化）

v1.1 原文 "≥ 2/3 外折的内层 Δscore > 0" 作废，替换为：

> 对每个 outer fold k，条件边际规则在**该折自己的 I1、I2、I3** 上独立执行：**至少 2/3 inner subfold（即 3 中取 2）的 Δscore > 0**。

理由：OF1 配方不得引用 OF2/OF3 较晚时期的 inner 证据（破坏逐折 OOF 因果性）。其余三条件（mean Δscore ≥ 0.003、任一 inner fold Δ 不低于 −0.005、不违反 §2.1 与覆盖率下限）不变，且同样只在该折 I1–I3 上评估。

## §2.4 补充（变更 D，C01–C12 平分规则）

组合间平分（前项全等才进下一项）固定为：
1. `stability_objective` 较高（`mean(inner_scores) − 0.5·std`）
2. inner mean 较高
3. inner std 较低
4. **C 编号较小**

第 4 项只负责确定性，不代表偏好。§2.3 代表候选的六级平分规则（stability → mean → std → turnover → coverage p10 → 固定 candidate_order）维持 v1.1 不变，两套规则各管各的层，不得混用。

## 明确不变清单（本版未触碰）

- fold-equal 主口径 `fold_equal_mean_score = 0.36829`；pooled ≈0.36692 强制次级并列，禁择优（RULING-1）；
- λ = EWMA 当期信息权重、`s_t = λ·r_t + (1−λ)·s_{t−1}`、λ∈{0.05,0.10,0.20}、无平滑=`none`+`null`、EWMA 边界七条、计算顺序与单一函数要求（RULING-2）；
- Ridge `{ridge_R, ridge_RA}` / CatBoost `{cat_R, cat_RA, catr_R, catr_RA}` 枚举与 inner-only 代表选择、六级平分、无代表处置（RULING-3）；
- C01–C12 参数表与 `w_ridge` 枚举方向；
- §2.1 三条件数值（0.80 / 0.70 / 200）、§2.2 阈值（0.003 / −0.005 / 覆盖率下限）；
- A8 预算 = 4（RULING-4）与其允许/禁止变化清单；
- §7 replay 验收只认证据、REPLAY_DIVERGED 处置、replay-certified development OOF 统计定位；
- final/holdout 继续封存。

## 生效条款

- 正式融合模块（`scripts/task5_fusion_formal.py`）开工判据更新为：**实现内登记 SHA == 本文件 SHA256**；
- 本文件冻结之前，生产 `freeze-inner`、outer-apply、outer-score 一律保持硬阻断（现状即如此，不因本版改变）；
- v1.1 中与新定义冲突的旧表述（若有残留）以本版 §2.0–§2.4 补充为准，其余条款 v1.1 继续有效。
