# S4U 执行宿主补充证据 — T-S4U 补充证据 / POST-BC HOST EVIDENCE ADDENDUM

**Commit 名**: Commit D: S4U execution-host evidence addendum
**性质**: 纯证据提交 (evidence-only)。时间上发生在 G 终局跑与 BC-OK **之后**，不属于原 T 段，不改写原 T/G 记录。
**基线**: H_BC = `4a457f5`（BC-OK 达成时的 HEAD；链日志原文 `BC-OK head=4a457f5 dirty=0`；G 终局跑 23:54:52→00:17:27，96 文件 / 1691 用例 / skipped=0 / dirty=false）。
**范围承诺**: 本提交相对 H_BC 仅 (a) 新增本目录 13 件，(b) `docs/retired_source_governance_events_v1.jsonl` 追加一行；`certalpha/ scripts/ tests/ protocol/` 与数据面零变化（提交前以 name-only diff + 定向 diff 双重核验，结果记于提交说明）。

## 1. 三段式对外口径

1. **BC-OK@H_BC** — 原 E→R→F→A→T→G 链在 H_BC=`4a457f5` 完成通过。
2. **S4U-EVIDENCE-ADDENDUM@H_D** — 本提交：BC-OK 之后追加的执行宿主 (S4U) 证据；仅文档与证据变化。
3. **EXACT-HEAD-PASS@H_D** — 在本提交形成的 HEAD（H_D）上执行 G-prime exact-head 全量复验，判据 failed=0 / skipped=0 / dirty=false。
   - **G-prime 结果不写回 Git**（避免 H_D→H_E 解释循环；最终 runtime manifest 本身绑定 H_D 即构成证明）。
   - **隔离目录机制偏差记录**：裁定原文指定用户级临时目录下的隔离路径，但 `certalpha/test_manifest.py::resolve_dir` 的 fail-closed 收口拒绝 checkout 根以外的路径（防跨 checkout 共写）。按"不绕门"原则改用仓内 `.runtime/exact-head/<head>/` —— 该目录被 `.gitignore` 覆盖（不入 Git），且在 `find_latest_manifest` 的 `.runtime/test-manifests/*/*` 扫描范围之外，隔离属性等价：独立子树、与 G 段清单互不可见、产物零回写。
   - **表述禁令**：不得压缩成"原 G 已证明 H_D"；不得写"S4U 已完成正式生产链验证"（除非下一次真实 S4U 实例实际完成整条正常工程链）。

## 2. S4U 任务定义变更（主任务事务）

- attempt1（非提权）：`Set-ScheduledTask -Principal` → `Access is denied.`（拒绝本身 CONFIRMED，两轮独立观察）。
- attempt2（一次性 UAC 提权）：**APPLIED**。三条验收比较全过：
  - 全量 XML SHA 变化（改前 `02bf147e…` → 改后 `f1aa1513…`）；
  - 结构化 leaf diff **恰 1 叶**：`LogonType: InteractiveToken -> S4U`（allowlist 内）；
  - LogonType 掩码后的归一化 SHA **相等**（Action / Arguments / WorkingDirectory / Triggers / RunLevel / MultipleInstancesPolicy 等逐字节未动）。
- 当前实例连续性：persistent 5/5 存活、启动时间未变、**未**启动第二实例、未停止/重启/重新触发（`current_instance_restarted=false`）。
- 状态口径：`S4U-REGISTERED`；`batch_logon_right = SUPPORTED-NOT-RUNTIME-PROVEN`；`full_chain_under_s4u` 见 §4。

## 3. 独立 S4U smoke（BC-OK 之后，一次性临时任务）

**设计**：临时计划任务（同一 UserId + S4U principal、RunLevel Limited、无触发器），只跑 `smoke_payload.ps1` 诊断负载 —— 不调用项目 runner、不读仓库数据、不读标签、不触 outer/score/holdout/final、不访问网络；完成后注销临时任务并回读确认。

**三轮尝试**：

| 轮次 | 时间(+08) | 方式 | 结果 | 证据件（本目录） |
| --- | --- | --- | --- | --- |
| 1 | 00:53 | 非提权 | **驱动 fail-open 缺陷**：`Register-ScheduledTask` 非终止错误 0x80070005 未入 catch，假记 `register=OK`（件内注记保留，作诚实取证；实际任务未创建） | `smoke_driver_report_attempt1.json` |
| 2 | 00:59 | 非提权（驱动已修 `'Stop'`+HRESULT 显式检查） | **DENIED**，`HRESULT 0x80070005`（注册 S4U 主体需提权；外部同型报告：StackOverflow 69209603、Microsoft Q&A 184857） | `smoke_driver_report_attempt2_denied.json` |
| 3 | 01:04 | **一次性 UAC 提权** | **PASS** → 状态升 `S4U-HOST-SMOKE-PASS` | `smoke_driver_report_attempt3.redacted.json`、`smoke_result_payload.redacted.json`、`smoke_launch_result.redacted.json` |

**裁定 12 条件（attempt3 全满足）**：

| # | 条件 | 读数 |
| --- | --- | --- |
| 1 | 记录当前用户身份 | 记录于仓外原件；包内为 `<LOCAL_ACCOUNT>` 占位 |
| 2 | Session ID | `0`（非交互会话） |
| 3 | 完整性级别 | `High`（见 §5 观察） |
| 4 | `%TEMP%` 写小文件 | `PASS`（写→读→删） |
| 5 | 本地 D: 临时目录建/写/读/删 | `PASS` / `PASS`（探测后清理） |
| 6 | 返回明确退出码 | payload `self_verdict=PASS`，驱动 `child_exit_code=0` |
| 7 | 不读仓库数据 | `repo_data_read=NONE`（仓库仅 `Test-Path` 布尔） |
| 8 | 不读标签 | `label_access=NONE` |
| 9 | 不调用 outer/score/holdout/final | `outer_execution=NONE` |
| 10 | 不改仓库 | `repo_porcelain_before=0 == repo_porcelain_after=0` |
| 11 | 不访问网络 | `network_access=NONE` |
| 12 | 完成后删除临时计划任务 | `smoke_task_removed=true`（回读为不存在） |

**最低通过条件 11 项**（逐项）：`task_definition_logon_type=S4U` ✓ / `task_started=true` ✓ / `task_completed=true` ✓ / `last_task_result=0` ✓ / `temp_write=PASS` ✓ / `local_d_drive_write=PASS` ✓ / `local_d_drive_readback=PASS` ✓ / `repo_porcelain_before==repo_porcelain_after` ✓ / `outer_execution=NONE` ✓ / `label_access=NONE` ✓ / `network_access=NONE` ✓ ⇒ **`S4U-HOST-SMOKE-PASS`**。

**smoke 不能证明**（如实边界）：完整正式链一定能 S4U 跑；第三方库/密钥/浏览器/网络盘可用；无路径权限 profile 差异；EFS 可访问；网络资源可访问。因此**不升** `PRODUCTION-S4U-FULL-CHAIN-PROVEN`。

## 4. 观察：post-migration 段的执行主体

- 22:07:04 主任务定义变更为 S4U（仅新实例生效）；22:45:10 原 Interactive 实例 CHAIN-FAIL 退出；**23:05:10 起的任务 tick 实例（S4U 定义）完成了 R 重签 → F 干净全量 → A 验收 → T → G 终局 → BC-OK**。
- 依据：定义回读（22:07 应用，其后实例继承）+ 23:07 起 session-0 进程的 `CommandLine` 从交互会话不可读（S4U 非交互实证）+ tick 时间格（每 20 分钟）与接力时刻吻合。
- 分级：F/A/T/G 段由 S4U 定义实例执行 = **SUPPORTED**（机制 + 观察）；E 段在迁移前（Interactive 实例）⇒ **不宣称**整链全程 S4U，**不宣称** `PRODUCTION-S4U-FULL-CHAIN-PROVEN`。

## 5. 提权检测器更正的五级证据分层（verbatim 口径）

| 命题 | 证据等级 |
| --- | --- |
| 原检测器输出 `elevated=False` / Medium-other | CONFIRMED（原始记录直接证明） |
| 检测器实现存在缺陷（`WindowsIdentity.Groups` 不含 `S-1-16-*`） | CONFIRMED（代码路径 + 复测可证） |
| attempt2 实际获得完成注册所需的足够权限 | SUPPORTED（拒绝 vs 成功对照） |
| attempt2 运行于 High Mandatory Level | SUPPORTED（无当时 `whoami /groups` 直证） |
| 任务定义成功变为 S4U | CONFIRMED（前后 XML + 任务回读） |

**观察**：smoke attempt3 的 payload 读到 `integrity=High`（尽管任务 RunLevel=Limited）。推断：S4U 令牌由 LSA 派生自用户完整令牌，RunLevel 在 S4U 下可能不生效 —— **SUPPORTED**（无本机策略直证），不升 CONFIRMED。`cwd=System32` 属 S4U 无交互 shell 初始化的预期形态。原检测器记录**不改写**（见 `s4u_integrity_detector_note.md`）。

## 6. attempts 账本说明

原始 `scheduled_task_s4u_attempts.jsonl` **只含 attempt 2**，不作为两次主任务尝试的完整账本；完整两轮见本目录派生件 `scheduled_task_s4u_attempts_derived_v1.jsonl`（`derived=true`、`source_files` 列全，原件字节不改）。

## 7. 证据来源与脱敏

- **仓外冻结**：`evidence-staging/s4u-20261001/` —— 30 件原始件入索引 `raw_evidence_index.json`（schema `certalpha-s4u-raw-evidence-index-v1`，sha256 `ee5a560f9325050985a2e0c63cedeba9b5243ec696648a71acbf99613b69907b`，`source_git_head=45cd6cc`），冻结时源→副本 SHA 逐字节 0 例外；smoke 子目录另存三轮尝试工装与原件。
- **本目录件**均为**脱敏派生副本**。占位符约定：`<LOCAL_ACCOUNT>`（账号/邮箱）、`<USER_SID>`、`<MACHINE_NAME>`（主机名）、`<LOCALAPPDATA>`、`<TEMP>`；`semantic_fields_removed=false`（语义字段全保留，仅身份与用户 Profile 路径脱敏）。
- **行尾与编码**：统一 LF、无 BOM（仓约定；原始 PowerShell 件为 CRLF/BOM）—— 逐件变换记录于 `evidence_index.json` 的 `transformations` 字段；仓外原件字节不动。
- **提交前隐私扫描**：本目录全文件 + 台账新行，扫描账号/邮箱/SID/主机名/用户 Profile 路径/仓真实盘路径 → 目标：零命中。

## 8. 文件清单

见 `evidence_index.json`：每件 `name / sha256 / size / class / origin / transformations`（+脱敏件的 `redactions`）。仓外 30 件原始清单以 `raw_staging_index` 引用（其中 7 件工装脚本分类 `SCRIPT_NOT_FOR_REPO`，不入本提交）。
