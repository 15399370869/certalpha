# 题五提交链复核 v1（只读）

复核时刻：2026-09-30｜性质：**只读复核**，未执行 holdout、未执行 final、未生成正式提交、未读取测试 Y
口径：本文中 `0.36829` 一律为**无成本、三折、provisional development OOF**；fold1 replay DIVERGED、G16 未通过均已披露。
复核方式：逐环节回读既有产物与代码契约，全部结论以现场哈希/计数为据，不引用未重算的数值。

## 1. 端到端环节与状态

| 环节 | 实现件 | 现场证据 | 状态 |
| --- | --- | --- | --- |
| E1 数据与固定切分 | `split_manifest.json`、`task5_seal.verify_fixed_split` | 固定 `final_val` 窗口由代码常量硬校验，改 manifest 不解锁 | GREEN |
| E2 特征与 PIT | `feature_manifest.json` + `features/*.parquet` | 67 件 / 2,529 MB；PIT 前缀探针在验收件内 | GREEN |
| E3 因子与选择 | `nested/fold{1,2,3}/factory/selected.json`（冻结） | 三折各 120 候选 → 底线 114~116 → 剪枝后 89~90 → Top20 | GREEN（本阶段不改写） |
| E4 模型与前处理 | `ml/ml_ledger.json`、`ml/ensemble_ledger.json`、`ml/best_params.json` | recipe_hash 64-hex 完整；ml_ledger 单 provenance | GREEN |
| E5 后处理与冻结配方 | `ml/turnover_ledger.json`、`task5_final.load_frozen_recipe` | lam=0.05 / beta=0.7 / band=0.125；ensemble 与 best_params 绑定校验 | GREEN |
| E6 一次性 holdout 封印 | `scripts/task5_seal.py`（JSONL 哈希链 v2） | **`final/final_val_consumption.jsonl` 不存在、`final/locks/` 不存在 ⇒ 从未预占** | PENDING（未授权） |
| E7 终版拟合与提交导出 | `task5_final.do_final` + `submission_from_panel` | 代码就绪；本次修复落此；须 E6 的 committed 记录才解锁 | PENDING（未授权） |
| E8 结果校验/评分参照 | `certalpha/evaluate_official.py`（= 赛方 `evaluate.py` 同哈希 `72dc5998…`） | 与附件逐字节相同 | GREEN |

## 2. 现行 `final/submission.csv` 的判定

现场回读（只读）：

1. `task5_data/final/` 仅两件：`final_ledger.json`（626 B）、`submission.csv`（62,650,719 B，sha256 `ccfae606de773d62…`）。
2. 格式面全绿：1,599,600 行 × 3 列 `ts_code,trade_date,pred`；与 `测试集_X.csv`（168,825,396 B，sha256 `dceffbf68bbab07a…`）逐行键相等（行序保持 = True）；`ts_code` 全 9 位、前导零保留；`trade_date` 为整数型；`pred` 全有限；重复键 0；`validate_submission` 返回 `violations: []`。
3. 协议面不成立：其 `final_ledger.json` 记录 `protocol_hash = efc3a1490177abe0`（**16-hex 旧口径**），而现行 `task5_seal.full_protocol_hash()` 明确定义为 **64-hex**；该件 `frozen_at = 2026-09-17 23:13:29`，早于本轮全部审计修复（P0 印花税单位、v1.1 执行协议、v3 候选包换代）。

判定：现行 `submission.csv` 属**历史草稿**，格式有效但不受现行协议绑定；不得作为最终交付件，须由 E6→E7 在现行协议下**一次性重建**。

## 3. 本轮修复在链中的位置

1. 落点：`scripts/task5_final.py::submission_from_panel`（E7），按 `(ts_code, trade_date)` 双键对回测试集原行序，并对缺键/重复键/非有限值 fail-closed。
2. 影响面：仅提交导出路径；`certalpha/official_metric.py` 保持批协议登记字节 `ba88822367cba78f…` 不变 ⇒ G3 `protocol_diff` 归零、R19 验收件 K3 恢复 GREEN。
3. 与原逻辑差异：旧逻辑按「日期首次出现顺序」映射；当前测试 X 的首次日期恰为升序，故历史提交**未被证明错配**，本修复是防输入重排的静默错配。
4. 测试契约：`tests/test_submission_row_alignment.py`（15 项：乱序映射、缺键、重复键、非有限值、行序/前导零保持）。

## 4. 未执行环节与放行条件

1. E6 holdout（一次）：须先取得授权；执行序 `--mode holdout --dry-run` → 预占 `reserve_final_val` → 评估 final_val 窗口 → `commit_final_val` 写 committed。
2. E7 final（一次）：`require_committed(holdout_id, protocol_hash, recipe_hash)` 只接受同一 holdout_id + 同 64-hex protocol_hash + 同 recipe_hash 的唯一 committed 记录；随后全训练段重拟合 → 生成 `submission.csv` + 三钉（`prediction_sha256`、`submission_sha256`、`test_input_sha256`）。
3. E8 评分（赛后）：仅在官方评分器下进行，不得为优化生成/读取/探测 `测试集_Y.csv`。
4. 硬约束：holdout 稳定身份 `stable_holdout_id()` 全局仅一次；**协议变化不解锁**；崩溃只留 `reserved`，无二次机会。
5. 当前阻塞：holdout/final 属未获批能力（`OUTER-EXECUTION-NOT-AUTHORIZED` 同级的封存项），故 E6/E7 一律 PENDING，不以任何诊断或历史件替代。

## 5. 结论

1. 链上 E1–E5、E8 可复核且自洽；E6/E7 代码就绪但**未执行、未授权**；现行提交件为旧协议历史草稿。
2. 最小放行清单：① 授权 holdout/final（一次）；② 在现行协议下重算 64-hex `protocol_hash` 并写入 committed 记录；③ 生成提交后回读三钉与 `validate_submission`；④ 交付件冻结与 SHA 归档。
3. 本复核不改动任何受控标签、账本或提交件；不产生新的模型分数主张。
