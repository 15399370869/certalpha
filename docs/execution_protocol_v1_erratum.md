# 执行协议 v1 勘误 — 印花税费率单位错误（P0）

**状态标记（对外声明用）**

- `EXECUTION-PROTOCOL-V1-SUPERSEDED-UNIT-ERROR`
- `NO-REAL-OUTER-RUN`

> 本件是 `docs/execution_protocol_v1.json` / `.md` 的正式勘误记录。**v1 两个文件保持字节不变**
> （sha256 = `32fbf15cc67f83f986bf2713fb01c465cb482fa07b0b560155657d6a5ab3bb48`），
> 不删除、不静默改写；其哈希自此列入 superseded 清单，禁止用于任何真实运行。
> 活动协议为 `docs/execution_protocol_v1.1.json` / `.md`（协议 ID `retired_source_execution_cost_v1_1`）。
> 本件自身不是授权凭证；不改变任何 G13 / boundary 决策。

## 1. 错误字段与正确值

| # | 位置 | v1 错误值 | 正确值 | 换算依据 |
|---|------|-----------|--------|----------|
| 1 | v1 JSON `fees.stamp_tax.calendar[0].rate_bps` | `100.0`（=1%） | `10.0`（=0.1%） | 千分之一 = 0.1% = 10bps（规格 §7.2 原文） |
| 2 | v1 JSON `fees.stamp_tax.calendar[1].rate_bps` | `50.0`（=0.5%） | `5.0`（=0.05%） | 万分之五 = 0.05% = 5bps（财政部减半公告） |
| 3 | v1 JSON `fees.stamp_tax.oof_window_applicable.value` | `"100bps"` | `"10bps"` | OOF 三外折最晚 2023-08-07 → 适用 10bps 档 |
| 4 | v1 MD §5 费用（第 53 行） | 「1990-01-01 起 100bps、2023-08-28 起 50bps；OOF 窗口适用 100bps」 | 10bps / 5bps；OOF 10bps | 同上 |
| 5 | `certalpha/execution_rates.py` STAMP_TAX_INTERVALS | `rate_bps=100.0` / `rate_bps=50.0` | `10.0` / `5.0` | 费用公式 `notional × rate_bps / 1e4` 下 100bps 实收 1% |
| 6 | `tests/test_execution_core.py` G4 金标断言 | 卖 100,000 分 → 期望印花税 1,000 分 | 100 分（08-28 后 50 分） | 手算金标全部重列（见 §4） |
| 7 | `docs/execution_candidate_runbook_v1.md` 输入清单费率行 | 「卖出 2023-08-27 前 100bp / 08-28 起 50bp」 | 10bps / 5bps | 同表 |

## 2. 错误机制与定性证据

- **机制**：C0 转录环节把千分数换算成 bps 时放大约 10 倍——千分之一（0.1%）被写成 100bps（1%）。
  费用公式 `notional × rate_bps / 1e4` 本身正确，输入费率错 → 卖出印花税系统性高估 10 倍。
- **规格原文是正确的**：`docs/retired_source_execution_cost_supplement_v1.html` §7.2 明确写有
  「此前股票交易卖出按千分之一……当前 OOF 期间应使用 **10 bps** 卖出税率，不能用今天的 5 bps 回填」。
  **错误发生在 v1 协议转录，不在规格**；规格 HTML 无需修订。
- **协议内部自相矛盾（铁证）**：v1 JSON `oof_window_applicable.note` 写着
  「OOF期间用**10bps**, 禁用今天5bps回填」，同一对象的 `value` 却是 `"100bps"`；
  同条 note 的断日依据（外折最晚 2023-08-07）与 100bps 档在数值上不可能同时成立。

## 3. 影响范围

进入过错误值的载体：协议 JSON、协议 Markdown、`execution_rates.py`、G4 测试金标、候选 runbook。
**未进入**：规格 HTML（原文正确）；无成本 OOF 全部数字 —— 0.36829 为 **provisional development OOF（无成本口径）**，另有 pooled 0.36692（629 日）、0.36569（626 日共同集）、三折 0.34297·0.38511·0.37678 —— 均为 no-cost 口径，与费率无关；G8 零成本基线；成本瀑布层序；
冲击/滑点参数（cap=100bps 是冲击上限，与印花税同单位不同费率，非本错误对象）。

## 4. 真实影响评估

- **没有产生任何真实 outer 成本结果**：outer/holdout/final 从未加载（G13 三道闸 fail-closed
  `PASS-BY-DENIAL` 有测试证明；仓内零 outer 结果目录）。
- **没有成本后报告需要撤回**；不存在按错误费率挑参数的风险实例。
- 受影响的只有**纯合成费率数值断言**（G4 金标）与协议/文档表述——本次一并修正并重钉哈希。
- 结论：无需作废任何已发布数字；属实现期零数据可见的前瞻修复（`visible_execution_data: false`）。

## 5. 金标对照表（修正后，卖出名义 → 印花税，整数分）

| 卖出名义 | 2023-08-27 及以前（10bps=0.1%） | 2023-08-28 起（5bps=0.05%） |
|----------|--------------------------------|-----------------------------|
| 1,000 CNY（100,000 分） | **1.00 CNY**（100 分） | **0.50 CNY**（50 分） |
| 10,000 CNY（1,000,000 分） | **10.00 CNY**（1,000 分） | **5.00 CNY**（500 分） |
| 100,000 CNY（10,000,000 分） | **100.00 CNY**（10,000 分） | **50.00 CNY**（5,000 分） |

买入恒为 0；舍入 half-up 到分；金额分进分出。佣金独立金标（不被最低 5 CNY 掩盖）：
成交额 100,000 CNY × 2.5bps = **25.00 CNY**（2,500 分）。

## 6. 治理结论

1. v1 状态 = `EXECUTION-PROTOCOL-V1-SUPERSEDED-UNIT-ERROR`（由本件记录，v1 文件不改字节）。
2. 活动协议 = v1.1，新 ID `retired_source_execution_cost_v1_1`，新交叉钉哈希
   `d08e05de7f73626aa54a910f8929f15d8c1a9e065f1e2e007ffa0f2adb3129b4`（JSON↔md 双向钉）。
3. 代码 `PROTOCOL_ID`、CLI 协议路径、常量绑定测试同步切到 v1.1；旧哈希禁止出现在任何
   真实运行命令中。
4. 单位防复发：v1.1 新增顶层 `units` 块（`1 bps = 0.01% = 0.0001`），所有费率字段强制
   `rate_bps + rate_decimal + example` 三联标注；金额=整数分，权重/参与率=decimal，
   σ20=decimal，舍入=half-up 到分。
5. 修复前后均在 `visible_execution_data: false`（零真实执行数据）状态下完成；
   `real_outer_runs_of_v1 = 0`。

## 7. 验证记录（2026-09-27 回填）

- 定向回归全绿：`test_execution_core` **23/23**（含新增 G4-4 费率金标）、`c2_gates` 12/12、
  `c3_gates` 9/9、`test_retired_source_masks`（M5 AST）22/22、隔离件 11/11、`closeout_audit_fixes` 10/10、
  claims checker **PASS**（本件 0.36829 带 provisional 标记，不新增豁免）。
- 全量回归（`--refresh-inventory`，HEAD `6cbe555`）：**77 文件 / 1492 用例全绿，skipped=0，
  failed_files=[]，RC=0**；manifest `.runtime/test-manifests/09dbac422a083b56/6cbe55531e0a/`，
  `dirty_paths` 恰为登记中的 `tests/test_inventory.json`（登记提交后归零），
  运行时噪声 6 件（_r5_fixtures×4 + catboost×2）单列于 `runtime_noise_paths`。
- v1.1 交叉钉复核：JSON sha256 `d08e05de7f73626a…` == md `json_sha256` 行 == 磁盘字节重算，**MATCH**。
- 残余扫描：`100bp|50bp|rate_bps=100` 在 v1.1 协议、代码、测试、runbook 中**零命中**
  （勘误叙述与 v1 冻结旧件保留原表述；冲击 `cap=100bps` 属另一费率对象，非本错误）。
- 冻结件复核未动：STATE（仓外 `retired_source_data/fusion/`）=`a20f6c8d…` 钉值一致；
  收尾四件 git 历史止于 `f00e348`；preflight_v2 记录零改动。
- 零真实 outer 结果复核：仓内无任何 outer 结果目录；G13 三道闸 fail-closed 由
  `test_g13_authorization_gates` 证明（`PASS-BY-DENIAL`）；`real_outer_runs_of_v1 = 0`。

---
*勘误件 v1 · 2026-09-27 · P0 单位错误 · NO-REAL-OUTER-RUN*
