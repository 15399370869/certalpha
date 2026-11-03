# closeout-no-cost-v1.1 标签证据件（P9-8）

> 复核时间：2026-09-27T12:35Z（20:35 CST）· 复核方式：`git worktree --detach` 隔离 + 主仓 venv 只读三件 ·
> 本件记录复核过程；被复核态由标签自身钉住，不依赖本件所在提交。

## 1. 标签绑定

| 项 | 值 |
|---|---|
| 标签 | `closeout-no-cost-v1.1`（annotated，标签对象 489bf8c） |
| 目标提交 | `f00e348ff07eb4865adaf7790b261d02d39e2762`（E 系列收口末提交 = 纯无成本修复态；成本开发自其后 `ecbbd9b` 起，不入本标签） |
| 旧标签 | `closeout-no-cost-v1`（@ `7aa348e`）**保持不动** |
| 复核用 worktree | `certalpha_wt_f00e348`（兄弟路径，复核后已 `worktree remove`） |

选点理由：`f00e348` 是最后一个**只含无成本修复与证据**的逻辑提交——其后提交链（`ecbbd9b`…）为 p8 成本模块；`7aa348e` 为其前的清单重建点，`f00e348` 才是 E 系列（E1–E4+清单）全绿收口的终态。

## 2. 隔离复核结果（worktree 内，只读三件，逐字节输出摘要）

1. **`scripts/recompute_closeout_numbers.py` → rc=0 `PASS`**
   `pooled_oof_score=0.36692`、`fold_equal_mean_score=0.36829 (provisional)`、
   `n_oof_days=626`、`n_ic_days=629`、`n_turnover_days=626`、`diffs=[]`、
   `raw_out=CLOSEOUT_NUMBERS_RECOMPUTE_v1.json sha=aa44edd7030c…`。
2. **`scripts/check_closeout_claims.py` → rc=0 `PASS`**
   `violations=[]`、`files_with_trigger=11`、6 项豁免全部在册（`exemptions_unused=[]`）、
   `policy_sha256=31c7d146…`。
3. **`scripts/closeout_boundary_check.py` → 11/11 `PASS`**（B1/B2/B3a/B3b/B3c/B3d/B4/B5/B6/B7/B8），
   其中 B5 `items=17 issues=[]`、B6 `final_val_consumption.jsonl exists=False`（未消费）。
   见 §3 的路径绑定说明。

## 3. worktree 下 B3 报错的判定实验（非内容漂移）

在 worktree（兄弟路径）内运行时 B3 曾报
`STATE 严格读失败: StateConflictError: state_dimensions.determinism_protocol 与派生值不一致`。
判定步骤与结论：

1. `STATE.json` sha = `a20f6c8df2f64f0dff4d5ec2ea36c12d4e1595a0133523f59ddbc01908a38978`，
   与 p8 收口钉值一致，复核前后未变。
2. `git diff f00e348 HEAD -- certalpha/state_schema.py scripts/closeout_boundary_check.py` → **空**
   （两文件两版同字节）。
3. 同版 `f00e348` 脚本放回**主仓路径**执行 → **rc=0，11/11 PASS**。
4. 根因：`ss.load_state(..., repo_root=REPO)` 以脚本所在仓根路径解析 prereg 派生哈希，
   worktree 路径 ≠ STATE 记录的仓根 → 纯**路径绑定**；内容、STATE、外部工件均无漂移。

## 4. 数值与状态绑定（权威值以 closeout 证据件为准）

- fold_equal_mean = **0.36829（provisional，未升格正式指标）**；pooled = 0.36692；
  三折 0.34297 / 0.38511 / 0.37678；OF1/OF2/OF3 = row 口径（`f00e348` 清单 dirty=false 记录）。
- raw 数值基线：`CLOSEOUT_NUMBERS_RECOMPUTE_v1.json` sha `aa44edd7…`（本次复核重算 PASS、diffs=[]）。
- 授权边界（复核时点）：G16 **唯一红**（设计内）；batch5 `PENDING`（sha `ce2ec185…`）；
  legacy migration `PENDING`（审批单 sha `58765ac6…`）；outer apply/score `NOT-RUN`；
  holdout/final `SEALED`、`mounted=False`、final 消费账本不存在；云 replay `NOT-AUTHORIZED`。

## 5. 范围声明

- 本标签与本件只覆盖**无成本收尾态**；成本执行模块（协议 v1.1、execution_*、生成器、
  合成证据包）自 `ecbbd9b` 起在后续提交中独立演进，不在本标签范围内。
- 本件不改任何冻结件：STATE / 收尾四件 / `PREFLIGHT_V2_LATEST.json` / 旧标签均零改动。
