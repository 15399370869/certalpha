# 融合阶段预注册 v1.1（R17 裁定，2026-09-24）

状态: **已冻结**。任何阈值/组合表/时序承诺/语义的修改 = 新版本文件 + 用户裁定，旧版留档不删。
前置版本: `FUSION_PREREG_v1.0.md`（SHA256 `c9d5c18bffbc7e60ffe7e2e151e500fa38773389905cd69fcfb6d05f3a43dd03`，原样保留，不覆盖）。
本版修订动因: 用户 R16→R17 四项裁定（主口径 / λ 语义 / §2.3 代表枚举 / A8 扩批），**非**因数值高低而调参。

---

## 0. 总纪律（最高优先，违者本阶段作废）
- 所有新决策一律下沉到内层（inner-select）；**外折只出报告值，任何选择逻辑不得引用外折分数**。
- 12 组联合比较**只执行一次**；不得先挑一次 λ 再对同一三折重挑；失败组合记录不得删除。
- 组合必须编号并记录：动机、参数、输入/输出 SHA、结果。
- 融合产物隔离：全部写 `task5_data/fusion/`，**不得写 `ml/`**；输入只读（见 §5）。
- 定时任务每次触发先跑纪律与前置校验，任一不过即停并报告，绝不带病推进。
- **R17 新增**：`scripts/task5_fusion.py` 为 ANALYSIS_ONLY 诊断线，正式模式入口已硬拒（`--formal` / `CERTALPHA_FUSION_FORMAL=1`）。正式融合 = 新模块（§6），不得复用诊断线权重搜索逻辑。

## 1. 前置条件（全部满足才允许开工）
- **P1（R17 口径修订）** 全局 ML 账本 = **v7 corrected 24 键**、单指纹 `a27f54bd222b3eab`、协议 `task5-ml-v7-auditfix`、三折×8 键齐全且经隔离校验入账。
  （v1.0 原文「44 键 / `0cfc21a7`」已随 R14 作废，归档于 `ml/_archive_v5_provisional/`。）
- **P2（R17）** nested corrected 批 `c6740b32011b` 三折凭证 CLEAN + freeze n=19（`3af2564ab70e`）+ 报告双口径硬验收。
  **运行时证据缺口如实记录**：该批缺运行前封存的 `source_snapshot.zip` / 完整 `environment.json` / 批次级数据 manifest；云机原件回收失败（实例不可达，不补拍）。该批定位 = **provisional runtime evidence**，非 replay-certified。
- **P3** 本文件 SHA256 与 USER_RULINGS R17 登记一致。
- **P4（R17 新增，融合开工硬门前置）** **A8-4 REPLAY-CERTIFICATION 批完成并通过证据验收**（§7）。正式融合的代表选择与 12 组比较，输入只取 replay 批的 inner 产物。

## 2.1 跨族每日排名相关聚类（不得只用一张全样本 Pearson 阵）
1. 每日对有效股票横截面算 Spearman；2. 每对因子汇总每日相关序列；3. 统计量 = **中位数相关、p90 相关、可比较日期数**；4. 另算因子 **IC 日序列的 Pearson 相关**；5. 两类相关都高才判重复。

预注册重复判定（三条同时满足）:
- median(|daily Spearman|) > 0.80
- corr(IC_daily_A, IC_daily_B) > 0.70
- 有效共同日期数 ≥ 200

同簇保留优先级（排序规则，不机械删最优因子）: 内层 AlphaScore 更高 > 覆盖率 p10 更高 > 换手更低 > 不同市场状态下更稳定 > 与既有保留族差异更大。
族占比 **≤40% 软约束**：不作硬删，作同分/近分时的优先级规则；若某族占比 70%，报告必须明确写出是"真实集中信号"还是"同质化风险未消除"，二者必居其一。
**R17 落码要求**：本节三条件须由新模块独立实现并可单测（v1.0 时未落码，列为缺口 F4）。

## 2.2 条件边际选择（不得单看单因子 IC）
- 基线：Ridge with current selected factors；候选：基线 + factor f。
- 比较量：inner-select score / IC / turnover / coverage。
- 保留条件（预注册，全满足）：
  - 平均 Δscore ≥ 0.003
  - ≥ 2/3 外折的内层 Δscore > 0
  - 任一折 Δscore 不低于 −0.005
  - 不违反 §2.1 冗余规则与覆盖率下限
- **边际选择必须用每折的 inner-select；禁止把三折 outer score 拼起来筛因子。**
- **R17 落码要求**：以上四条件独立实现+单测；每次加入候选后重算完整目标，记录候选集合、加入前后分数与停止原因。

## 2.3 代表模型枚举与选择（RULING-3 裁定版，替换 v1.0 本节）
候选集合（**对称完整枚举**，不因 dry run 观察到的赢家而指定）：
- **Ridge 代表 ∈ {`ridge_R`, `ridge_RA`}**
- **CatBoost 代表 ∈ {`cat_R`, `cat_RA`, `catr_R`, `catr_RA`}**（RMSE/Rank × R/RA 四项）

代表选择**只允许使用该外折的 inner 证据**，对每个外折 k：
1. 在该折 inner folds 上独立评估所有允许候选；
2. 候选必须具备完整、有限的 inner 指标；
3. **至少 2/3 inner folds 的 AlphaScore > 0**（v1.0「符号一致且 ≥2/3 折为正向」表述含糊，作废）；
4. inner AlphaScore 均值 > 0；
5. 族内排序目标固定 `stability_objective = mean(inner_scores) − 0.5 · std(inner_scores)`；
6. 最高者成为该外折该族代表；
7. 平分时按下方预注册顺序裁决，**不得读取 outer score**。

决定性平分规则（依次比较，全等才进下一项）：
1. `stability_objective` 较高 → 2. mean AlphaScore 较高 → 3. std 较低 → 4. turnover 较低 → 5. coverage p10 较高 → 6. 固定 `candidate_order`。

固定候选顺序（仅用于统计项完全相同时的确定性裁决，**不代表偏好**）：
```
Ridge: ridge_R < ridge_RA
Cat:   cat_R < cat_RA < catr_R < catr_RA
```

某族无合格代表时：
- Ridge 候选全不过门槛 → 该折**不得**运行 Ridge-only 或 Ridge+Cat 正式融合；
- CatBoost 候选全不过门槛 → 允许 Ridge-only；
- 只有 CatBoost 通过 → 允许记录 Cat-only，**不得为凑"融合"名称强行加入 Ridge**；
- 两族都通过 → 才运行双族权重×平滑联合网格；
- **不通过的 C 编号仍须写失败记录，不得从 C01–C12 表中删除。**

历史诊断隔离：全局 OOF dry run 得到的 `{ridge_RA, catr_R}` 仅保留为诊断，强制标注
`selection_use = forbidden` / `provenance = global_outer_dryrun`；正式新模块**不得**将其作为默认代表输入。

权重枚举方向（防编号反转，钉死以 **Ridge 权重**为准）：
`w_ridge ∈ {0.25, 0.50, 0.75}`，`w_cat = 1 − w_ridge`。

## 2.4 联合组合上限：12 组（RULING-2/3 裁定版，编号冻结）

| 编号 | w_ridge / w_cat | 平滑 |
|---|---|---|
| C01 | Ridge-only | `smoothing=none`, `lambda=null` |
| C02 | Cat-only | `smoothing=none`, `lambda=null` |
| C03 | 0.50 / 0.50 | `smoothing=none`, `lambda=null` |
| C04 | 0.25 / 0.75 | λ=0.05 |
| C05 | 0.25 / 0.75 | λ=0.10 |
| C06 | 0.25 / 0.75 | λ=0.20 |
| C07 | 0.50 / 0.50 | λ=0.05 |
| C08 | 0.50 / 0.50 | λ=0.10 |
| C09 | 0.50 / 0.50 | λ=0.20 |
| C10 | 0.75 / 0.25 | λ=0.05 |
| C11 | 0.75 / 0.25 | λ=0.10 |
| C12 | 0.75 / 0.25 | λ=0.20 |

### λ 语义（RULING-2，替换 v1.0 §2.4 待裁条款）
**λ = 融合后日度横截面排名分数 EWMA 的「当期信息权重」，与 Ridge 的 L2 正则强度完全无关。**
```
s_t = λ·r_t + (1−λ)·s_{t−1}
```
- `r_t` = 当日成员排名按可用成员重新归一化后的融合分数；`s_t` = 平滑后分数；
- λ 越小历史惯性越强，越大对当日新排名反应越快；
- 候选值 `λ ∈ {0.05, 0.10, 0.20}`；字段名正式化为 **`ewma_current_weight`**；
- 本版**修正 v1.0 文档的反向公式，不改当前实现方向**（实现 `task5_turnover.smooth_panel`: `S[t] = lam·r[t] + (1−lam)·prev` 为准）。

**无平滑不得写成 λ=0**（按上式 λ=0 意为 `s_t = s_{t−1}`，完全冻结于历史）。无平唯一正确表示：
```json
{"smoothing": {"method": "none", "ewma_current_weight": null}}
```
正式配置示例：
```json
{"smoothing": {"method": "ewma", "ewma_current_weight": 0.05,
               "equation": "s_t = lambda * r_t + (1 - lambda) * s_prev"}}
```
Ridge 正则强度使用独立字段 **`ridge_alpha`**，禁止用裸字段 `lambda` 表示。

### EWMA 初始化与边界规则（钉死）
1. 每个外折开始时重置 EWMA 状态；
2. 不得把前一外折末尾状态传入下一外折；
3. 个股首次出现有效分数时令 `s_t = r_t`；
4. 个股中间缺失后重新出现，从重新出现的首个有效值重启；
5. 不跨不可交易/无有效预测的缺口携带陈旧分数；
6. λ 的选择只能来自对应外折的 inner-select；
7. outer fold 只能应用已冻结 λ，并**评分一次**。

### 正式计算顺序（钉死为唯一链路）
```
成员原始预测 → 每成员当日横截面 rank → 当日按可用成员重新归一化权重
→ r_t → EWMA 平滑得 s_t → pin/jitter/交易可行性处理 → 官方指标
```
搜索阶段、outer apply、最终产品阶段**共用同一函数**，禁止三处复制实现。

## 2.5 OOF 口径（RULING-1，新增节）
```
primary_metric  = fold_equal_mean_score = mean(OF1, OF2, OF3)
secondary_metric = pooled_oof_score（按 OOF 日等权的敏感性统计）
```
- 主口径**只能**是三外折等权均值，不因 pooled 值更高或更低而改变；
- `pooled_oof_score` 为**强制并列披露**的次级指标，不得删除或降为内部隐藏字段；
- **禁止**在两个口径之间按数值择优；
- 当前 corrected development OOF：`fold_equal_mean_score = 0.36829`（OF1 0.34297 / OF2 0.38511 / OF3 0.37678），`pooled_oof_score ≈ 0.36692`（按日集合口径见报告 `aggregation` 域）；
- 旧字段 `mean_scores` 仅作 `fold_equal_mean_score` 别名保留兼容，标记 **deprecated**；
- `diagnostic_block_q10`（当前 0.35198）继续定位为**诊断统计**，不得称为主指标置信下界；
- 报告须含 `aggregation_rule_frozen_before_comparison: true`。
```json
{"primary_metric": "fold_equal_mean_score",
 "fold_equal_mean_score": 0.36829, "pooled_oof_score": 0.36692,
 "fold_scores": {"OF1": 0.34297, "OF2": 0.38511, "OF3": 0.37678},
 "aggregation_rule_frozen_before_comparison": true}
```

## 2.6 分层报告最低要求（每个 OOF 报告，六维）
| 维度 | 最低要求 |
|---|---|
| 月度 | 每月 IC、超额、换手、覆盖率、有效交易日 |
| 状态 | 高波动/低波动（必要时趋势/非趋势）；状态变量只用 ≤t 可得的市场数据；**分类阈值须逐折取该折训练期（R16 已落码：`median(vol20 | date < fold val_start)`），禁用未来窗口定义状态**；每状态 ≥40 交易日，否则只报描述性观察、不作结论 |
| 覆盖 | 每日有效股票数、覆盖率 p10、缺失集中度 |
| 横截面 | 日均股票数、Top10% 名义持仓数、实际可选数量 |
| 族别 | 因子族占比、族内相关、leave-family-out 结果 |
| 风险 | 最差 10 日、最长负贡献区间、折间离散度 |

## 3. 时序承诺（排期目标，不替代验收门槛）
- 09-27 ~ 10-02：完成 §2.1/§2.2（因子集 + 可进入融合的模型代表）并冻结。
- 10-03 ~ 10-06：**只执行一次** §2.4 的 12 组联合比较。
- 联合比较之后：§2.6 分层报告与最终裁定文档。
- 禁止：先挑一次 λ、再对同一三折重新挑一次。
- **R17 明示**：上述窗口为排期目标；P1–P4 与 §7 验收门槛未过则顺延，**不得为赶窗口降配**。

## 4. 验收标准（FUSION-STAGE2-DONE 硬判据）
- (a) 保留因子集有 SHA 记录，选择证据全部为 inner 来源（代码审计自查：0 处引用 outer 分数作选择）。
- (b) C01–C12 结果全在（含失败组合），每项带动机/参数/输入输出 SHA。
- (c) 分层报告六维齐，状态报告含每状态样本天数计数。
- (d) 融合输出全部位于 `task5_data/fusion/`，`ml/` 零改动（前后 SHA 比对）。
- (e) `task5_data/fusion/fusion_run.log` 每步带时间戳留痕。
- (f) **R17 新增**：主口径与次口径双披露；`ewma_current_weight` / `ridge_alpha` 字段无混用；无平滑记为 `method=none, lambda=null`。
- (g) **R17 新增**：融合输入全部来自 P4 通过的 replay-certified 批（旧 provisional 批只作审计对照，不作选择证据）。

## 5. 数据与隔离
- 输入（只读）：replay 批的 `nested/batches/<batch>/fold{K}/` inner 产物与 `ml_outer` 预测、`labels/y_dev.*.parquet`、`split_manifest.json`、内层切分 `ML_INNER_FOLDS_V2`。
- 输出（隔离区）：`task5_data/fusion/`（聚类表、边际表、冻结因子集、12 组结果、分层报告、run log）。
- 脚本：正式融合 = **新模块**（§6）；`scripts/task5_fusion.py` 保持 ANALYSIS_ONLY 且正式入口硬拒。

## 6. 正式融合新模块（R17 契约）
- 路径：`scripts/task5_fusion_formal.py` + `certalpha/fusion_core.py`（纯函数核，可注入合成数据）。
- 必守：只使用 inner evidence 选成员/权重/λ/状态规则；outer OOF 只用于冻结后的独立评估（每折 score-once）；成员当日缺失时按可用成员重新归一化；分数计算统一走冻结的 normalize/pin/jitter 路径（单一函数）；C01–C12 精确映射；§2.3 代表枚举与平分规则；状态阈值因果可用；产物写 `task5_data/fusion/`。
- 开工判据：**预注册文件 SHA 与实现内登记 hash 完全匹配**后才允许运行；不匹配 → 拒跑。

## 7. A8-EXT-1 / REPLAY-CERTIFICATION（RULING-4）
预算：**A8 批次预算 3 → 4，只增加一个批次**。
固定动机：现有 corrected OOF 批缺少运行开始前封存的 `source_snapshot.zip`、完整 `environment.json` 与批次级数据 manifest。本扩批仅用于证据链补全后的 replay certification，**不是**因现有 OOF 分数高低增加试验机会；属治理缺陷驱动，非性能重试。

允许变化：运行前源码快照 / 完整环境 manifest / 批次级数据 manifest / scope 标签 parent-child-meta 强校验 / 自定义模型列表与 manifest 一致性修复 / 原子写入 / fold credential 强化 / 报告双聚合 / 因果状态阈值 / 字段 schema / 不改变数值的缓存与日志修复。
**不允许**：依据 0.34297/0.38511/0.37678 改因子阈值；依据 dry run 更换代表候选；依据 pooled/fold-equal 高低改主口径；扩展权重或 λ 网格；调 CatBoost/LightGBM 超参求高分；删除表现差的外折；读取 holdout/final 或 final-val 标签。

behavior-changing 纪律：任何改变训练/预测数学语义的修复，必须在**运行前**列入 protocol diff、明确标记 `behavior-changing`、生成新 protocol hash；**不得运行后再补解释**。

验收只看证据，不设性能门槛（禁"分数至少 0.36829"式判据）：
1. 三折是否全部按同一 batch manifest 完成；
2. 源码、环境、数据证据是否完整；
3. 标签作用域是否准确；
4. 配方是否与预注册一致；
5. outer score 是否每折恰一次；
6. 预测差异能否按 protocol diff 解释；
7. 无法解释的差异是否如实标记。

结果分歧处置：不因新结果低回退旧结果；不因新结果高宣称独立确认；先比 factor set / recipe hash / prediction SHA / 环境；无法解释 → 标记 **REPLAY_DIVERGED**，停止正式融合 outer 评分，**不自动批准第五批**。

统计定位：即使 replay 完全成功，也只证明「同一冻结管线在完整证据链下可重现」，不能把已被多次查看的三个时间外折重新变成统计上未见过的验证集。新批称 **replay-certified development OOF**，不得称 new independent OOF。真正独立泛化判断仍留给尚未读取的 holdout/final（继续封存）。

执行顺序（R17 钉死）：①冻结 v1.1 → ②完成新模块设计（先不执行 outer 融合评分）→ ③修 batch snapshot/环境/数据血缘/scope/credential → ④合成+篡改测试 + formal preflight → ⑤启动唯一一次 A8 第四批 → ⑥三折全完成后一次性出双口径报告 → ⑦对比旧 corrected 批生成 `REPLAY_COMPARISON.json` → ⑧证据通过后正式融合只用新批 inner 产物选择 → ⑨冻结融合配方 → ⑩在新批 outer folds 各评分一次 → ⑪不运行 holdout/final，不读 final-val 标签。
