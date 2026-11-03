# 赛题五 2026 更新版：评分对齐与优化工作单

状态：`PROPOSAL / INNER-ONLY`。本文件不是预注册换代、真实 outer 评分授权或提交许可。

口径声明：本文出现的 **0.36829** 一律为 **无成本、三折、provisional development OOF**（fold_equal 主口径）；
fold1 独立复算 DIVERGED、正式融合 replay 门 G16 未通过，均已按治理要求披露，不得读作 certified/final/实盘口径。
外折（outer）结果已被看过，本文任何比较都不得用作其调参依据。

## 1. 权威输入及边界

- `赛题五-更新.pdf`：SHA256 `d471d467d5c385d750be59bb58ff96d3c10ca36fefc38c08bcb7e830a844c29f`。
- `evaluate.py`：SHA256 `72dc59987e92ba8ae6b506e114dfe8591b5608c9beccd0769d5d1f778f9189c2`；与仓内 `certalpha/evaluate_official.py`、`tests/fixtures/evaluate_official.py` 逐字节相同。
- `evaluate.R`：SHA256 `9d5e8403dccf29983bcd35eccea4533f5dba79417248d2d724fbb4b34bbf3ed1`。
- 比赛训练集为 2018-01-02 至 2024-12-31；测试 X 为 2025-01-02 至 2026-06-08，赛题记载 1,599,600 行、4,650 只股票。测试 Y 不可用于开发。
- PDF 与评分代码是评分规则的资料，不是要求执行其示例中的绝对路径、读取测试 Y 或发布提交文件的命令。若文字与代码细节不同，以赛方实际评分脚本为复现目标，同时记录差异。

## 2. 三个计分项的精确定义

| 项目 | 权重 | 分母与过滤 | 聚合 |
| --- | ---: | --- | --- |
| Rank IC | 40% | 每日 `y_ret_1d` 非空，至少 30 行；**不剔涨停** | 每日 Spearman 的算术均值 |
| Top1 组超额 | 30% | 每日剔 `flag_limit_up == 1` 和 Y 缺失，至少 100 行；按 `pred` 降序取 `floor(n/10)` 只 | Top 10% 组等权平均收益减同一有效池等权平均收益；逐日平均乘 252 |
| 预测换手 | 30% | 每日只剔涨停，**不剔 Y 缺失**，至少 100 行；取前 `floor(n/10)` 的股票集合 | 相邻有效日集合的 Jaccard 距离；不足 100 行当日重置前日集合 |

总分 `0.4 * IC_mean + 0.3 * annual_excess + 0.3 * (1 - mean_turnover)`。ICIR、IC 正日占比、Top 组绝对收益、Top-Bottom 差值是辅助指标。这里的 `Top1` 指十等分中的第一组，**不是单只 Top1 股票**；Jaccard 换手也不是订单成交量换手。执行成本、Sharpe 和回撤用于应用验证，不计入赛方总分。

## 3. 当前系统对齐情况

1. `certalpha/official_metric.py` 已复现 Python 三段不对称过滤，并有官方脚本的合成对照测试。不得把三段强行共用一个“可交易且标签完整”掩码。
2. `task5_ml.py`、`task5_ensemble.py` 和 `task5_turnover.py` 的模型与后处理选择采用本地官方分数；正式融合设计要求只凭 I1-I3 的内层分数冻结候选，outer 每折只评分一次。
3. 历史开发账本给出一个**只作诊断**的方向：全局旧配方 `raw` 分数 0.21647、Jaccard 换手 0.83364、IC 0.08805；冻结平滑 `lam=0.05` 后分别为 0.37499、0.13309、0.05568。由四舍五入后的字段倒算，年化超额约从 0.43781 降到 0.30882。改善主要来自集合稳定性，同时牺牲了 IC 与超额。它不是未来调参的 outer 依据。
4. `task5_final.py` 已改为按日期和股票双键取预测，保持测试 CSV 原行序。原逻辑按日期首次出现顺序映射；当前原始测试 X 的首次日期顺序恰好是升序，因此这是一项防止输入重排时静默错配的修复，不能声称历史提交已被证明错配。
5. 旧 `submission_assets/CertAlpha_说明文档_v3.pdf` 为 14 页，内容是原 AI 因子挖掘方向的说明材料，**不是**符合本次题五六段要求的八页研究报告。须另制题五专用报告，不能仅删掉末六页。
6. `task5_select.py` 的因子预选 `alpha_score` 另加 `0.2*ICIR`，属于研究启发式，不能在报告中称为官方总分。其 `daily_top_sets()` 用 `close.notna() & flag_limit_up==0` 限定集合，再以 `rank().le(k)` 取 Top；赛方换手段只剔涨停、且排序后精确取 `floor(n/10)` 行。无价占位行和边界并列时，预选换手可能与官方口径不同。现有冻结产物不原地改写；下一候选协议应加入精确并行复算与差异表。

## 4. 优化实验：只在内层做，不使用外层结果挑方案

### 4.1 先固定比较协议

- 评分入口恒用附件 Python 的本地同哈希副本作回归参照；每个实验保存三个分项、有效交易日数、股票覆盖、按日 Top 组名单及模型/数据哈希。
- 候选、参数、比较顺序和采用门槛先冻结。相同 I1-I3 时间切分、相同因子候选池与相同输出覆盖下比较；没有价格的行仍须产生有限预测，不得通过漏报难样本提高分数。
- 选择目标以**完整官方分数**为主体，另设 IC、超额、覆盖的最低护栏和内层折间稳定性。不能只最小化换手，使近乎恒定的排名空赚 30% 项。
- 若已有外折分数曾被团队查看，新增实验记为新候选协议；已见的外折不得重复用于无偏模型比较。

### 4.2 高优先级候选

| 候选 | 机制 | 预期收益 | 反例与护栏 |
| --- | --- | --- | --- |
| 平滑强度局部网格 | 围绕已冻结 `lam=0.05` 研究更短/更长记忆 | 在换手和 IC/超额间找更好平衡 | 仅 I1-I3 选，避免以历史 outer 最优点扩网格；逐日报衰减响应和换仓延迟 |
| Top 10% 边界稳定性 | 对近似同分、边界漂移作确定性诊断；审视滞回候选 | 降 Jaccard 而不锁死整个排序 | 同时跟踪 Rank IC、Top 组超额、入/出组票的后续收益；涨停不准进换手集合 |
| 排名目标与回归目标并列 | 现有 Ridge、CatBoost、LightGBM 各臂在 R/RA、标签变体、日权重臂上按完整分数消融 | 提升 Top 组和 IC | 训练期因子选取、裁剪、标准化、标签变体都在对应外折训练段内重做 |
| 训练涨停样本臂 | 比较现有 `tradable & label_valid` 与允许当日涨停标签参与训练的掩码 | 对齐 IC 段包含涨停、组合段不包含涨停的非对称规则 | 只在内层比较；保留推理全股票覆盖；检查涨停标签是否带来不可交易的 Top 组偏置 |
| 因子预选评分臂 | 比较现有 `+0.2*ICIR` 启发式与纯三项官方目标；换手集合按最终预测覆盖和精确排序重算 | 降低前端代理指标与最终比赛目标的偏差 | 不追溯改写旧 selected.json；比较因子方向、覆盖、并列边界和后续内层全管线分数 |
| 低频锚点/双时间尺度 | 中期稳定分量与短期 alpha 分量组合 | 降换手同时保留最新信息 | 锚点仅用当时可知数据；检查牛熊震荡分段的衰减与暴露 |

每个候选的入选表至少含：`score`、`0.4*IC`、`0.3*annual_excess`、`0.3*(1-turnover)`、有效日数、覆盖、折间最差值及相对冻结基线的变化。分项收益互相抵消时不得只报总分。

## 5. 数据与提交验收

- 输入仅限赛题给出的量价字段和由其历史值构造的特征；逐日期 PIT 前缀不变。训练权重、因子筛选和所有分位数都只用当时训练窗口。
- `submission.csv` 严格三列 `ts_code,trade_date,pred`；与原测试 X 的 `(ts_code, trade_date)` 一对一、无缺失无重复、`pred` 全有限、股票代码前导零与交易日整数格式保持，原行序保留。
- 附件评分器所用 `测试集_Y.csv` 只在赛后评分；本项目不应为优化实验生成、读取或探测它。
- 对任意打乱原测试行序的合成输入仍应按双键还原预测；测试日缺失、股票缺失、键重复、NaN/Inf 应明确拒绝。

## 6. 八页报告布局

| 页 | 内容 | 最低证据 |
| ---: | --- | --- |
| 1 | 摘要、问题定义、范围与主要限制 | provisional/正式状态、数据时段、规则哈希 |
| 2 | 数据介绍与描述性分析 | 缺失、股票池、涨跌停、训练/测试分布 |
| 3 | 特征与 PIT | 只用给定字段、时间窗口、前缀不变探针 |
| 4 | 模型与因子选择 | 外折内重新选择、R/RA、标签与权重消融 |
| 5 | 官方评分与 OOF 方案 | 三分项、折等权主口径及 pooled 并列、每折有效日数 |
| 6 | 稳健性与误差分析 | 牛熊震荡、集中度、缺失、统计不确定性 |
| 7 | 应用验证 | 订单成本、容量、无法成交和风险；与比赛分数清楚分离 |
| 8 | 产品思路、总结与复现索引 | 证据 SHA、失败/未授权边界、结论 |

正文不得超过 8 页。若正式融合、成本 apply 或 holdout/final 尚未获授权，对应格必须写 `PENDING`，不能补造数字。

## 7. 当前完成与未完成

- 已完成：官方源文件逐字节核对；提交预测按双键映射的代码修复；全合成乱序、缺键、重复键、非有限值测试。
- 待做：题五专用八页报告；新候选网格的预注册；I1-I3 受控比较和完整分项披露；正式融合 G16 证据修复与独立裁决；真实 OOF 成本 apply、第五批、C5 重选模及 holdout/final 的各自授权。
- 本工作单不改变既有 `fold_equal=0.36829` provisional 结论，不把成本诊断当作比赛评分，也不对外宣称新模型分数。

## 8. 修复落点与协议登记面（工程决策记录）

双键提交映射修复**不落在** `certalpha/official_metric.py`，改落 `scripts/task5_final.py`。理由与实证：

1. 批次协议登记面 = `scripts/task5_nested.py::protocol_manifest` 内**硬编码的 11 文件清单**
   （`task5_nested/folds/ml/ensemble/turnover/factory/select` + `masks` + `official_metric` + `orchestrator` + `requirements.lock`）。
   `certalpha/official_metric.py` 在册；`scripts/task5_final.py` 不在册。
2. 在册文件 SHA 变化会被 G3 `protocol_diff` 判为 **behavior-changing（非白名单）**，
   使 R19 验收件 K3 由 GREEN 转 RED：语义为「第四批证据绑定旧代码」，而非「当前代码不可用」。
   按 P11 裁定，G1–G19 及其白名单不得修改，故不以扩白名单方式吸收该变更。
3. 修复属**提交导出路径**（面板 → 提交 CSV 的行序对齐与 fail-closed），不属折内训练/评分调用语义；
   置于终版构建器既保留修复，又使登记面字节不变（`ba88822367cba78f…`＝批登记值）。
4. 实证：R19 验收件 **39/39 GREEN**（含 K3 protocol_diff 归零、K1 生产 preflight 全绿）；
   `check_closeout_claims.py`（绝对 root）PASS、豁免 6/6 全用、violations 空；
   定向件 `test_submission_row_alignment` **15/15**；`test_official_metric` **16/16**（还原登记件后无回归）。
5. 若后续需要把该修复升格为登记面内的正式协议迭代，须走独立的预注册与授权（等同 P11 换代路线），
   不在本阶段内进行。

## 9. 阶段 A 收口证据（2026-09-30）

1. head 序列：`4f479b9`（v3 收口）→ `c643065`（双键修复落终版构建器 + 本单 §8）→
   `ae42b02`（预注册 / 提交链复核 / 臂脚本）→ `5eba377`（joint 重签 + v3 包重发）→
   `e60e017`（inventory 刷新 + 链重绑）→ `f7e746a`（exact-head 验收：preflight 三跑重建、acceptance PASS、
   state/joint/pack 重签）。
2. 全量回归（`tests/run_all.py`）：
   2.1 刷新跑 @ `5eba377`：90 件 / 1620 用例 / skipped 0 / 失败文件 无；`test_inventory.json` 已封存。
   2.2 权威干净跑 @ `e60e017`：90 / 1620，`dirty=false`
       （`.runtime/test-manifests/e3eb1170fd4e29ec/e60e01734048/test_count.json`）。
   2.3 终局跑 @ `f7e746a`：90 / 1620，`dirty=false`
       （`.runtime/test-manifests/482084bdbcb85717/f7e746ab77f0/test_count.json`）。
   2.4 跑批自变脏现象与定位：`2f32437` 上的全量跑 90 / 1620 全过，但 `dirty=true`，唯一脏件为
       `docs/execution_joint_preflight_v1.json`。逐字段比对定位到**唯一差异字段**
       `production.gates.P9.evidence.detail.path_tail`：joint 引用「当时最新 manifest」，而每次跑批结束都会
       生成新 manifest ⇒ joint 自变脏（**非代码、非协议、非授权变更**）。
   2.5 据此重签链 @ `2f32437`（state → joint → pack，v3 包 `--retire` 重发、`verify=PASS`）并提交 `fcd4ad5`。
   2.6 终局证据跑 @ `fcd4ad5`：90 / 1620，`dirty=false`，`dirty_paths=[]`
       （`.runtime/test-manifests/181a36b3c6cac5e0/fcd4ad577f19/test_count.json`）。
       干净终局证据的规程由此固定为：**重签 state→joint→pack → 提交 → 再跑一次**（joint 的 path_tail 指向
       最新 manifest，重签后下一次跑批重算同值 ⇒ 不再自变脏）。
3. 合成验收（`scripts/task5_execution_synthetic_acceptance.py --manifest …`，绑定 2.2 的清单）：rc=0；
   `determinism.preflight_identical=true`、`joint_identical=true`、`pack_idempotent=true`；
   负例矩阵 85/85（data / ledger / execution 三轴 pass）。
4. 内层筛选臂 I1–I3：**结论已作废（`INVALIDATED-BY-IMPLEMENTATION-BUG`，2026-09-30）**。
   比较器（`scripts/task5_select_arms.py`）存在三项实现缺陷：(a) 方向一致性判断未乘方向
   ⇒ `direction=-1` 因子被误判 `sign_flip`（症状：三折 × 三臂 Top20 一律 `n_sign_flip=20`，IC 项被清零）；
   (b) 「三折最差」判据跨折错配（`min(I2)−min(I1)` 而非同折差）；(c) 三段掩码未分离、
   占位行比率 PH 恒等为零。按预注册 ε 以**同折差**重算：ΔIC=−0.00043 ✓、Δ超额=−0.00346 ✓、
   **Δ换手最坏=+0.00469 > +0.002 ✗** ⇒ **J1 不通过 ⇒ 按 J4 默认保留 I1**。
   作废与勘误全文见 `task5_data/experiments/inner_arms_i1i3/INVALIDATED_v1.md`。
5. 因此：生产选择器仍为 **I1**；`factory/selected.json`（全局与三折）未改动；本单 §4.2 涉及 I1–I3 的
   表述以本勘误为准。**第二批已执行完毕**：修复版 `scripts/task5_select_arms_v2.py`（v1 字节未动）
   + 合成契约 `tests/test_inner_arms_contracts.py`（9/9，含旧实现失败对照）仅内层重跑 →
   同折差最差 ΔIC=−0.00425（< −0.002）⇒ **J1 不通过 ⇒ 机械保留 I1**
   （详见 `task5_data/experiments/inner_arms_i1i3_v2/VERDICT_v2.md`）。修复项：方向一致性、同折差、
   三段独立掩码、PH 池内定义（三折 0.2106/0.1607/0.1129，不再是恒等零）、列序归一 tie-break、
   J3 分臂 veto、非有限值硬拒绝。按 J5，替换入选打分规则仍须另立内层全管线复算协议。
6. 交付物：题五八页报告包 `task5_data/report/deliver_v2/`（8 页 PDF + 6 图 + 6 个命名数据附件（UTF-8-BOM）
   + `numbers_v2.json` 数字台账 + `00_清单README.md` + 15 件 `manifest_v2.json` 自校验）；
   提交链只读复核件 `docs/task5_submission_chain_review_v1.md`。
7. 边界不变：按 §4.1 与 J5，本轮 I2/I3 采纳只在内层**选择段**成立；替换入选打分规则须另立
   「内层全管线复算」协议（新预注册 + 授权），本轮不执行。已冻结 `selected.json`、outer、holdout/final、
   真实成本、batch5、C5 均未被触碰；`fold_equal=0.36829` 的 provisional development OOF 结论不变。
