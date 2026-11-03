# Task5 正式融合模块设计 v1

状态：**设计与骨架测试阶段**。本阶段不得运行 outer apply、outer score、holdout 或 final。

对应实现骨架：

- `certalpha/fusion_core.py`：纯函数核；无文件路径、无标签加载、无官方评分导入。
- `scripts/task5_fusion_formal.py`：inner 证据编排与逐折冻结；outer 阶段当前硬阻断。
- `tests/design_task5_fusion_formal_skeleton.py`：全合成骨架测试。

## 1. 安全边界

正式流程按能力拆成四个进程阶段：

1. **inner-select**：只挂载当前外折的 inner 标签 scope 和 inner 预测，选择因子、代表、C01--C12。
2. **freeze**：不加载标签，规范化配方并生成 `recipe_sha256`，原子写入且禁止覆盖。
3. **outer-apply**：只挂载冻结配方和 `ml_outer` 预测；不挂载 outer 标签，只生成融合预测及 SHA。
4. **outer-score-once**：单独能力进程；只在 P4 通过后打开当前外折标签一次，写不可变结果和消费事件。

当前骨架只允许在显式 `--synthetic` 和隔离临时根目录中演示 1--2。生产
`freeze-inner` 与 3--4 均保持硬阻断，直到第 3--5 步及 P4 完成。

## 2. 每个外折的状态机

```text
INNER_FOLDS_READY
  -> REDUNDANCY_CLUSTERED
  -> FACTORS_CONDITIONALLY_SELECTED
  -> FACTORS_FROZEN
  -> INNER_EVIDENCE_READY
  -> REPRESENTATIVES_SELECTED
  -> C01_C12_EVALUATED_ONCE
  -> INNER_FROZEN
  -> OUTER_APPLY_PENDING
  -> OUTER_PREDICTION_FROZEN
  -> OUTER_SCORE_AUTHORIZED
  -> OUTER_SCORED_ONCE
```

任何失败进入 `FAILED_CLOSED`，不得跳过状态、覆盖配方或重新比较 C01--C12。

三个外折各自拥有独立配方：

```text
fusion/frozen/fold1/fusion_recipe.json
fusion/frozen/fold2/fusion_recipe.json
fusion/frozen/fold3/fusion_recipe.json
```

OF1 的配方不得引用 OF2/OF3 的 inner 证据；各折 outer score 也不得参与其他折的选择。

## 3. ML_INNER_FOLDS_V2 契约

预注册引用了 `ML_INNER_FOLDS_V2`，当前仓库尚无单一事实源。正式执行前必须新增版本化 manifest，不能用一个 60/40 select 段冒充三个 inner folds。

建议定义：对每个外折 k，候选表达式只在 outer-train 前 60% 的 mining 段产生；剩余 40% 按交易日连续等分为 I1、I2、I3。每个 inner fold 使用 expanding fit：

```text
fit_end(Ij) = first_day(Ij) - EMB
validation  = Ij 的连续日期块
```

硬条件：

- I1--I3 均位于当前 outer fold 的训练区间；
- 三段不重叠，按时间递增；
- fit 不包含当前 inner validation 及其未来；
- 每段最少 60 个有效交易日；
- manifest 记录日期、整数位置、EMB、日历 SHA、父数据 SHA 和生成代码 SHA；
- manifest SHA 进入每个代表证据、组合证据和最终 recipe。

### 预注册文字冲突

v1.1 §2.2 仍写“≥2/3 外折的内层 Δscore > 0”。若先汇总 OF1--OF3 的 inner 证据再冻结 OF1，会让较晚外折训练期的信息进入 OF1 配方，破坏逐折 OOF。正式执行前应通过勘误或新版本明确为：

> 对每个 outer fold k，条件边际规则在该折 I1--I3 上独立应用；至少 2/3 inner subfold 的 Δscore > 0。

骨架已经按这一因果解释要求每条选择证据同时绑定 `outer_fold` 和完整 I1--I3，混折或包含 `outer_*` 字段会 fail closed。预注册文字未修正前只能运行合成测试，不能运行正式选择。

## 4. §2.1 与 §2.2 的上游接口

两步都在**当前 outer fold 的 I1--I3** 内完成。不能把三个 outer folds 的结果先汇总成一个全局因子集，再回填给 OF1。

### §2.1 冗余聚类

计划加入 `fusion_core` 的纯函数接口：

```python
pair_stats = daily_rank_correlation_stats(factor_panels, ic_daily)
clusters = build_redundancy_clusters(pair_stats, thresholds)
keepers = choose_cluster_keepers(clusters, inner_factor_metrics)
```

输入只含 I1--I3 的逐日截面排名与 IC 日序列。对每对因子记录：

- `median_abs_daily_spearman`；
- `p90_abs_daily_spearman`；
- `n_common_days`；
- `ic_daily_pearson`；
- 输入日期集合 SHA。

重复边严格使用三条件交集：

```text
median_abs_daily_spearman > 0.80
and ic_daily_pearson > 0.70
and n_common_days >= 200
```

`n_common_days` 在同一 outer fold 的 I1--I3 日期并集上计算，不跨 outer fold。若不足 200 天，该因子对只能记“证据不足”，不能判重复。

产物：

```text
fusion/inner/foldK/factor_pair_stats.json
fusion/inner/foldK/factor_clusters.json
fusion/inner/foldK/cluster_keepers.json
```

### §2.2 条件边际选择

计划接口：

```python
result = conditional_marginal_select(
    baseline="ridge_current_selected",
    candidates=fixed_candidate_order,
    evaluate_inner=inner_evaluator,
    thresholds={"mean_delta": 0.003,
                "positive_inner_folds": 2,
                "worst_delta": -0.005},
    max_rounds=20,
    max_evaluations=800,
)
```

每次评估都必须返回 I1、I2、I3 的 score/IC/turnover/coverage。固定候选顺序在第一次评估前写入 SHA；每轮加入因子后，下一轮以新基线重算完整目标。以下任一情况立即拒绝候选：

- 平均 Δscore 小于 0.003；
- I1--I3 中不足两折 Δscore 为正；
- 任一 inner fold Δscore 小于 -0.005；
- 违反 §2.1 冗余规则；
- coverage p10 不达门槛；
- 达到 20 轮或 800 次评估预算。

产物保留所有成功和失败尝试：

```text
fusion/inner/foldK/marginal_trials.jsonl
fusion/inner/foldK/selected_factors.json
```

`selected_factors.json` 的 SHA 必须进入所有模型代表证据和最终 recipe。代表模型不得使用不同因子集偷偷重比。

### §4 实现落地（变更 2，2026-09-24）

已落码于 `certalpha/fusion_core.py`，全合成测试 `tests/test_fusion_selection_core.py`（35/35）。实际接口与上方「计划接口」的差异登记如下（以代码为准）：

| 计划接口 | 实际实现 | 说明 |
|---|---|---|
| `daily_rank_correlation_stats(factor_panels, ic_daily)` | `daily_spearman_series(a, b, min_cross_section=30)` + `factor_pair_statistics(a, b, ic_a, ic_b, ...)` | 拆两层：逐日截面 Spearman 与因子对统计。统计字段与上文清单逐名一致（`median_abs_daily_spearman` / `p90_abs_daily_spearman` / `n_common_days` / `ic_daily_pearson` + 输入日期集合 SHA） |
| `build_redundancy_clusters(pair_stats, thresholds)` | `build_redundancy_graph(rows, outer_fold=None)` | 返回连通分量 `clusters` + 逐对状态 `pair_status` / `pair_status_all` + `graph_sha256`；未知状态直接 raise |
| `choose_cluster_keepers(clusters, inner_factor_metrics)` | `choose_cluster_keepers(clusters, factor_metrics, *, family_share_soft_limit=0.40)` | 六级裁决；族占比只披露不机械删除（`soft_constraint=reported_not_enforced`） |
| `conditional_marginal_select(baseline=…, candidates=…, evaluate_inner=…, thresholds=…, max_rounds=20, max_evaluations=800)` | `conditional_marginal_select(baseline, candidates, evaluator, redundancy_result, max_rounds=20, max_evaluations=800, *, outer_fold, thresholds, min_coverage_p10)` | 多一个**必填** `redundancy_result`（§2.1 证据的 fail-closed 挂载点）与 `outer_fold`（证据折绑定）；位置参数 `evaluator` 即 `evaluate_inner` |

硬约束（合成测试锁死）：证据必须同时绑定单一 `outer_fold` 与完整 I1--I3；缺任一对的冗余证据 → fail closed；evaluator 或冗余证据出现外层字段（`outer_score` / `fold_equal_mean_score`）→ 拒；每轮以新基线重算完整目标；失败尝试全部留档不删；同输入 → 同选择、同台账、同哈希。阈值按 §2.2：Δscore 均值 ≥ 0.003、≥2/3 inner 折为正、最差折 ≥ −0.005。

## 5. inner evidence schema

每个外折只允许一个输入：

```text
fusion/inner/foldK/inner_evidence.json
```

顶层至少包含：

```json
{
  "schema_version": "fusion-inner-evidence-v1",
  "evidence_scope": "inner",
  "outer_fold": 1,
  "source_batch": "<A8-4 batch>",
  "inner_fold_manifest_sha256": "...",
  "input_hashes": {},
  "representative_evidence": [],
  "combination_evidence": []
}
```

代表证据必须完整列出 6 个候选，每个候选包含 I1--I3 AlphaScore、平均换手和 coverage p10。缺候选、NaN、枚举外候选、重复候选或任何 `outer_*` 字段均拒绝。

## 6. 代表选择

候选：

- Ridge：`ridge_R`, `ridge_RA`
- CatBoost：`cat_R`, `cat_RA`, `catr_R`, `catr_RA`

资格：I1--I3 全部有限，至少两折 AlphaScore 大于零，均值大于零。

排序：

```text
mean - 0.5*std
-> mean
-> lower std
-> lower turnover
-> higher coverage p10
-> fixed candidate order
```

全局 dry run 的 `{ridge_RA, catr_R}` 不作为默认值，也不允许进入输入 schema。

## 7. C01--C12

C01--C12 映射由 `fusion_core.COMBINATION_CATALOGUE` 单一定义。无平滑使用 `method=none` 和 `ewma_current_weight=null`。C04--C12 的 λ 为当期权重，公式为：

```text
s_t = lambda*r_t + (1-lambda)*s_prev
```

所有 12 个编号都必须有记录。缺少某族代表时，对应编号写 `status=unavailable` 和原因，不能删行。可用编号写完整 I1--I3 分数。每个外折只比较一次，并按 `mean-0.5*std` 冻结一个编号。

## 8. 单一信号实现

`build_fused_rank_signal()` 是 inner search 和未来 outer apply 的共享入口：

```text
成员当日 rank 面板
-> 每个股票/日期按可用成员重归一化权重
-> EWMA
```

股票缺失一天即结束连续状态，重新出现时以当日值重启。每个外折单独调用，因此不跨折传递 EWMA 状态。未来的 normalize/pin/jitter 适配器必须包在这个共享入口之外，并由 inner 与 outer 共用同一个版本和哈希。

## 9. 冻结配方

冻结件必须包括：

- outer fold；
- replay batch；
- prereg SHA；
- inner-fold manifest SHA；
- 六个代表候选的完整审计结果；
- C01--C12 的完整结果，含 unavailable；
- 被选代表和组合；
- 所有输入 SHA；
- `outer_score_status=NOT_AUTHORIZED`；
- 规范化 JSON 的 `recipe_sha256`。

同一路径若已有不同内容，拒绝覆盖。修改 inner evidence 必须产生新 recipe 路径或先走显式作废流程，不能原地重冻。

## 10. 未来 outer apply 与 score-once

P4 通过后才实现和启用两个独立入口。

### outer apply

输入：只读的 `fusion_recipe.json`、已冻结的 `ml_outer` 预测及其 SHA。进程不挂载标签目录。

动作：

1. 验证 recipe、代表预测和 prereg hash；
2. 调用与 inner search 相同的 `build_fused_rank_signal()`；
3. 调用同一个版本的 normalize/pin/jitter 适配器；
4. 写 `outer_prediction.parquet.tmp`，校验后原子发布；
5. 写预测 manifest，状态变为 `OUTER_PREDICTION_FROZEN`。

禁止：计算 IC、超额、换手、final score，或导入 outer 标签。

### outer score-once

单独进程和权限，顺序写死：

1. 取得 `<batch, fold, recipe_sha>` 的独占锁；
2. 检查不存在 authorized/scored 事件和 outer result；
3. 先原子写 `authorized` 事件，**授权写入即消费次数**；
4. 再打开当前 fold 唯一标签 scope，并验证 parent/child SHA；
5. 调用官方 scorer 一次；
6. 原子写 `outer_result.json`；
7. 写 `scored` 事件，绑定 result SHA；
8. 释放锁。

进程失败发生在第 3 步之后也不得自动重试评分；须人工审计 authorized 事件。选择模块永远不导入或回读 `outer_result.json`。三个折完成后，独立报告器只做披露：主口径 fold equal，pooled 强制并列。

## 11. 第 3--5 步串行门槛

### 第 3 步：证据链修复

完成后才进入 preflight：

- batch 级 data manifest；
- source snapshot 和完整 environment；
- scope parent-child-meta 严格绑定；
- frozen recipe 完整语义比较；
- fold credential schema；
- 原子写与不可覆盖；
- `ML_INNER_FOLDS_V2` 单一事实源；
- protocol diff 明确区分 behavior-changing 与 governance-only。

#### 第 3 步实现落地（变更 3，2026-09-24）

对照上清单，落地如下（以代码为准）：

- **batch 级 data manifest**：`scripts/task5_nested.py` 新增 `save_batch_data_manifest(batch_hash)`，
  批次启动时一次性封存全部数据件（rel + 字节数 + SHA256 + 自校验 `manifest_sha256`），
  三折共用、幂等可重验；父目录自动创建。
- **子进程只读在册件**：`certalpha/task5_masks.py` 新增 `_verify_batch_manifest_binding`——
  注入 `CERTALPHA_BATCH_DATA_MANIFEST` 即 fail-closed：打开前核验清单自校验 + 在册 + SHA；
  未注入（兼容/单测路径）跳过。
- **scope parent-child-meta 严格绑定**：生产端升级为 `scope-meta-v2`（含产物自身 SHA、
  行数、作用域上界），消费端核验 `parent_dev` / `parent_sha256`，`load_panel` 接线核验；
  `_sha256_file` 分块读取避免大件整读。
- **每阶段显式唯一 scope 上界**：`_scope_file` / `_scope_refit` 只读在册件；refit 阶段
  显式注入 `CERTALPHA_LABEL_SCOPE_END` + `CERTALPHA_LABEL_FILES`（防父 shell 残留，R16-9）。
- **fold credential schema**：折凭证新增「作用域在册性」检查——本折 inner
  （`train_select_end`）与 outer（`refit_end`）两个 scope 侧车均须在批次数据血缘清单
  内登记，声明了作用域却无在册件 → 报告面直接落项。
- **environment 完整重验**：正式模式（`CERTALPHA_FORMAL=1`）下清单缺件即硬伤；
  在册即全量重验（清单自哈希 + 逐件字节数 + 逐件 SHA256）；报告 out 仅披露廉价状态字段，
  完整重算归 `verify_batch_runtime_evidence`。
- **原子写与不可覆盖**：manifest/snapshot/scope-meta 一律 tmp.&lt;pid&gt; 写 + fsync + os.replace；
  `_zip_ok` 明确校验 CRC。
- **验收件**：`tests/test_r18_evidence_chain.py`，51 断言，全合成沙箱（不触生产数据根、
  标签树、账本），覆盖清单构造/密封/幂等/篡改（自哈希不符、字节数不符、内容 SHA 不符、
  上界不符、缺登记）与凭证在册性检查的正反两面。

### 第 4 步：formal preflight

必须全绿：

- prereg SHA 与实现登记值一致；
- A8 预算为 4 且第四批尚未消费；
- 源码、环境、数据、标签血缘 manifest 完整；
- final/holdout 未挂载；
- inner fold manifest 因果有效；
- 合成测试、篡改测试通过；
- `outer-apply`/`outer-score` 在 P4 前仍被阻断；
- 输出目录不存在冲突产物。

### 第 5 步：挂 A8-4 replay 批

preflight 产物 SHA 写入启动命令；云端先落运行前快照，再启动 fold1。三折必须使用同一 batch/data/environment/protocol manifest。该批不设性能通过线，不因分数低重跑，不读取 holdout/final。

P4 验收通过后，才提交第二个变更启用 outer adapter；启用变更仍需证明每折授权与评分各一次。


