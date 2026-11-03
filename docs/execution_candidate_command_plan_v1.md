# 执行候选 — 命令计划 (v1, 只备不执行)

状态标记: `OUTER-EXECUTION-NOT-AUTHORIZED` — 本计划内所有命令在取得
独立书面授权 (auth_real_oof_cost_apply) 前**只备不执行**; 现阶段每条命令的
预期行为是 fail-closed 拒绝, 这正是门在工作。

依赖文档: `execution_production_preflight_schema_v1.json` (P1-P12)、
`execution_authorization_request_template_v1.json`、
`execution_candidate_rollback_plan_v1.md`、runbook v1 (§3 已有细目)。

活动候选包: `docs/evidence/execution-outer-candidate-v3` (P11 输出路径归一化
换代; 由 `scripts/retired_source_execution_candidate_pack_v3.py` 构建)。v2 候选包与 v2
构建器**字节冻结为历史证据**, 由 v3 包内 `candidate_manifest.json` 的
`supersedes` 字段显式绑定 (三枚冻结 predecessor SHA 见 v3 构建器 `V2_EXPECTED`
与该 supersedes 字段; 本计划不抄钉值, 防 CP-7 裸 token 门); v2 不用于未来授权。

## 步骤 0 — 生产 preflight (授权前预期 rc=1 = FAIL-CLOSED)

```bash
# check 阶段 (默认; E5 起显式写出, 只读, 零账本写/零输出根创建)
# --out 须写绝对路径, 且文档不得写死本机盘路径 (包门 CP-7) ⇒ 用运行期求值形态。
# Git-Bash 下必须 `pwd -W` (原生 D:/ 形态): 裸 `pwd` 得 MSYS 形态 /d/…, 原生 Python
# 视其非绝对并继承盘符 ⇒ planned_root 静默改址为 D:\d\… (P11 仍放行, 落点错位; 复核 3)。
python scripts/retired_source_execution_audit.py preflight --scope outer --phase check \
  --out "$(cd .. && pwd -W)/execution_outer_v1" --scope-token <钉值>

# 三合一视图 (synthetic G1-G13 + 生产 P1-P12 + fusion 只读 sidecar;
# 生产段自带 --planned-root 默认 = 同一隔离根的绝对形态, 与本计划同源)
python scripts/retired_source_execution_joint_preflight.py --synthetic bind
```

- `--out` = 外层执行输出根 (P11 前置: 须隔离于仓库与
  `retired_source_data` 输入区, 且缺席/空)。**须绝对路径**——相对 `..` 不归一会把隔离根
  误判为仓内 (P11 恒 FAIL), 逐项实测见复核 3。check 阶段只验不建; reserve 才创建并落
  `.output_isolation` 标记。runbook v1 内 `--out evidence_execution/` 一行属
  check/reserve 分离前的旧写法, 以本计划为准 (差异登记, E6 复核)。
- 现阶段预期: `scope_gate` fail (G13 无授权) + `outer_inputs` fail
  (输入清单 9/9 PENDING) + `outer_adapter` fail (E020) → rc=1;
  `production_gates.verdict` = `OUTER-PREFLIGHT-FAIL-CLOSED`
  (P1/P4/P9 GREEN, P7 FAIL, 其余 PENDING) → joint 红属设计内。
- 授权后通过判据: P1-P12 全绿 (见 schema `exit_states.all_green`)。
- 输出: JSON 报告; 任一 fail 即中止, 不写任何账本 (check 恒零写)。

## 步骤 1 — 输入清单回填 (授权后; 回填即只读装载, 仍不执行 apply)

```bash
# 1a. 按 template 字段逐项回填 path/sha256/bytes/rows, status PENDING-AUTHORIZATION → READY
# 1b. 现场重算校验 (E021 路径含入闸先于读; E022 哈希):
python -c "import json,sys; from pathlib import Path; sys.path.insert(0,'.'); \
from certalpha.execution_adapter import validate_manifest; \
print(len(validate_manifest(json.loads(Path('docs/execution_input_manifest_template_v1.1.json').read_text('utf-8')), allowed_roots=[Path('<授权输入根>')])) )"
```

- 任一输入不可读/哈希不符 → 中止 (输入失败 token 不消费)。

## 步骤 2 — 单次 outer 运行 (授权后; 三道闸: G13 → E020 → P5/P6 输入)

```bash
python scripts/retired_source_execution_audit.py run --scenario outer \
  --scope-token <钉值> --out evidence_execution
```

- 现阶段预期: G13 拒绝 (rc=1); 即便授权到位也停 E020_OUTER_ADAPTER_NOT_READY
  (rc=2) — 双门独立, 账本零写入。
- 授权 + adapter 认证 + P1-P9 全绿后的执行序:
  `preflight --scope outer --phase reserve --out "$(cd .. && pwd -W)/execution_outer_v1"`
  (reserve 的 `--out` 同样须绝对路径, 与步骤 0 同一根; 相对 `..` 形态 P11 恒 FAIL — 复核 3)
  完成 P10 (AUTHORIZED/STARTED 原子账本写, 按 token_fingerprint 一次一据)
  与 P11 (隔离输出根创建+标记)
  → 执行 → PUBLISHED/CONSUMED (执行段续写, 不重开 token)。
  reserve 在 P1-P9 任一非绿时 DENIED 零写 (输入失败 token 不消费)。
- 步骤 2 与步骤 3 的 `--out` / `--root` 指向证据包目录 (`evidence_execution`),
  与步骤 0/reserve 的隔离输出根 (运行期绝对 `"$(cd .. && pwd)/execution_outer_v1"`) 是两个不同角色:
  前者是**证据包落点**, 后者是**执行输出根 (P11 隔离对象)**。两者的收口统一
  属授权后执行序设计, E6 复核登记。

## 步骤 3 — 证据包校验 (G11)

```bash
python scripts/retired_source_execution_audit.py verify --root evidence_execution --name exec-outer
```

- 产物哈希 + 现场 code/policy/inputs 绑定, 任一不符 rc=1。

## 步骤 4 — 报告产出

- 包内 `report.html` 与 `metrics.json` 同源 (禁止二次录入数字);
- 预期输出全录于 `execution_candidate_expected_outputs_v1.json` (当前全 EXPECTED-NOT-CREATED)。

## 禁止事项 (授权前)

- 不运行步骤 1-4 中任何会产生真实结果的命令;
- 不加载 holdout/final, 不挂载 fusion 侧, 不重生成 fusion preflight;
- 不把本计划命令的"存在"解读为"已授权"。

## E6 复核登记 (2026-09-29)

### 复核 1 — runbook 旧形态行 (对应上文「差异登记, E6 复核」)

同一脚本、同机、check 阶段（零写）实测对照：

| 形态 | 参数 | rc | 语义 |
|---|---|---|---|
| 权威 (本计划步骤 0, 运行期绝对路径 `pwd -W` 形态) | `--scope outer --phase check --out "$(cd .. && pwd -W)/execution_outer_v1"` | **1** | `OUTER-PREFLIGHT-FAIL-CLOSED`：P1/P4/P9 GREEN、P7 FAIL（`official 缺失即 fail 不 skip`）、P2/P3 PENDING-AUTHORIZATION、P5/P6 PENDING-INPUTS、P8 PENDING-ADAPTER-CERT、P10/P11 PENDING-RESERVE（`isolated:true`）、P12 PENDING-AUTHORIZATION = 授权前预期 |
| 相对 `..` 形态（本轮修正前的文档行） | `--scope outer --phase check --out ../execution_outer_v1` | **1** | 同上，**外加 P11 FAIL**（`isolated:false`：`..` 不归一 ⇒ 隔离根被误判为仓内）⇒ 永不 all_green，授权后照此执行会当场卡死 — 见复核 3 |
| runbook 旧形态（裸 `preflight`） | 默认 `--scope synthetic`、`--out evidence_execution`、`--phase check` | **0** | synthetic 轴绿 + `official_noninterference: skipped (未提供 official 文件)` ⇒ **授权检查假绿** |

- 结论：runbook §1-A4 与 §3 步骤 0 两处旧形态行已就地修订为权威形态。缺 `--scope outer` 不是措辞问题——
  它把「当前必然 rc=1（设计如此）」变成 rc=0，fail-closed 判据被默认参数绕开。
- **本表勘误（与复核 3 同批）**：初次登记只截报告尾部，把红态概括为「P7 FAIL，其余 PENDING」，
  与逐门核读不符——精确状态为 P7 FAIL **且 P11 FAIL**（相对路径形态），其余各门的精确状态见上表
  （已按逐门实测值改写；差异不影响复核 1 的结论方向）。
- 隔离性复核：`../execution_outer_v1` 实测未被创建（check 只验不建 ✓），仓库树零改动 ✓。

### 复核 2 — 两个 `--out` 角色 (对应上文「E6 复核登记」)

| 子命令 | CLI 默认 | 角色 | E6 裁定 |
|---|---|---|---|
| `preflight`（`--phase check/reserve`） | `evidence_execution` | 执行输出根（P11 隔离对象；check 只验不建，reserve 创建 `.output_isolation`） | 必须显式 `--out` 且为**运行期绝对路径**（`"$(cd .. && pwd -W)/execution_outer_v1"`，Git-Bash 须用 `-W`）；相对 `..` 形态被 P11 假拒、裸 `pwd` 形态静默改址 — 复核 3 |
| `run` | `evidence_execution` | 证据包落点 | 维持（与本计划步骤 2/3 同源） |
| `verify` | `--root evidence_execution/` | 证据包校验根 | 维持 |

- 角色分列属实；但上文「runbook 内 `--out evidence_execution/` 一行属旧写法」的措辞对 `run`/`verify` 不成立
  （实测二者默认即该值，且与本计划步骤 2/3 逐字同源）。真正失效的是 preflight 行未显式给 `--scope outer` 与 `--out`
  （preflight 的 `--out` 默认值恰是 `evidence_execution`，即把执行输出根写成证据包目录）——已在复核 1 中修订并留证。

### 复核 3 — `--out` 相对路径被 P11 假拒（阻塞级；文档已修，代码归一化待裁决）

**现象**：此前文档钉的 `--out ../execution_outer_v1`（相对形态）在 check 形态下
`P11(output_isolation)` = **FAIL**（`precondition.isolated=false`）⇒ 该形态**永不** all_green，
授权后照文档执行 preflight 将 rc 恒 1，A4 判据（rc=0 且 `scope_gate.detail.outer=="allowed"`）无法达成。

**机制（代码级）**：`scripts/retired_source_execution_audit.py`（`_gate_output_isolation`）取

```text
out_name = getattr(args, "out", None) or "evidence_execution"
root_abs = root if root.is_absolute() else (REPO / root)
deny     = [REPO, REPO/"data", …, REPO/".runtime", REPO.parent/"retired_source_data"]
isolated = root_abs != REPO and all(not root_abs.is_relative_to(d) for d in deny)
```

`REPO / "../execution_outer_v1"` 得**未归一**路径 `…/certalpha/../execution_outer_v1`；
`Path.is_relative_to` 按词法前缀比较 ⇒ 命中 `REPO` 前缀 ⇒ `isolated=false`。机制证明（同机实跑）：

| 表达式 | 值 |
|---|---|
| `(REPO / "../execution_outer_v1").is_relative_to(REPO)` | **True**（误判为仓内） |
| 同上 `.resolve().is_relative_to(REPO)` | **False**（`..` 归一后真实位置 = 仓库外 ✓） |
| `.resolve()` | `<仓父>\execution_outer_v1`（本机即 `D:\…\ai挖掘因子\execution_outer_v1`） |

**对照实验**（同机、check 只读、零写复核 ✓；三形态仅 `--out` 不同）：

| 形态 | `--out` 传入值 | rc | P11 | `planned_root` |
|---|---|---|---|---|
| 相对（本轮修正前的文档行） | `../execution_outer_v1` | 1 | **FAIL**（`isolated:false`） | `…\certalpha\..\execution_outer_v1`（未归一） |
| 绝对 native（本计划现行, `pwd -W`） | `<仓父>/execution_outer_v1`（本机 = `…\ai挖掘因子\execution_outer_v1`） | 1 | **PENDING-RESERVE**（`isolated:true`） | `…\ai挖掘因子\execution_outer_v1`（意图根 ✓） |
| MSYS 形态（裸 `pwd`） | `/d/<仓父>/execution_outer_v1` | 1 | **PENDING-RESERVE**（`isolated:true`） | **`…\d\<仓父>\execution_outer_v1`**（盘符继承 ⇒ 静默改址、落点错位 ✗） |
| 绝对（远端探针） | `<系统临时目录>/exec_outer_probe` | 1 | **PENDING-RESERVE**（`isolated:true`） | 同左 |

**旁证（仓库权威）**：测试与 joint 实现均以**绝对形态**为准 —
`tests/test_execution_joint_preflight_gates.py:47` `PLANNED_ROOT = REPO.parent/"execution_outer_v1"`，
其 JP-9 要求 joint 生产段命令的 `--out` 与直连 CLI **逐项同源**；`scripts/retired_source_execution_joint_preflight.py:54` 默认同根。
即：相对写法**仅存在于文档**，是唯一脱队处。

**处置**：
1. 文档（本轮已修，授权无关、零行为变更）：本计划步骤 0 / reserve 行 / 复核 1、2 表，以及 runbook §1-A4 与 §3 步骤 0
   全部改为**运行期求值的绝对路径**形态（该根语义未变，仅书写形态修正）。
   首版修法「写死本机绝对路径」被包门 **CP-7**（`[Dd]:[/\\]Quantity|[A-Za-z]:\\Users` 禁现于文档）
   当场打回 ⇒ 采用运行期求值 `"$(cd .. && pwd -W)/execution_outer_v1"`：**同时满足 P11（绝对）与 CP-7（机器无关）**。
   Git-Bash 语义一处必须记下：裸 `pwd` 得 MSYS 形态 `/d/…`，原生 Python 视其非绝对并继承当前盘符 ⇒
   `planned_root` 静默变为 `D:\d\…`（P11 仍放行而落点错位）；**故文档统一钉 `pwd -W`**（三形态实测见上表）。
2. 代码归一化（比较前 `Path.resolve()`）**已获裁定批准并落地**（裁定分类：授权前的执行预检
   可用性修复 / fail-closed 语义保持修复，五项授权边界不变）：`scripts/retired_source_execution_audit.py`
   的 P11 输出根与 deny roots 在比较前做真实路径归一化（check/reserve 同源重算，MSYS 形态
   fail-closed 拒绝），随行新增 `tests/test_execution_output_path_gates.py`（T1-T10），并按裁定
   顺序触发 code manifest 换代、clean exact-head 全量、合成验收重签与候选包 v3 重封。
3. 旁项：`scripts/retired_source_execution_joint_preflight.py` 模块 docstring 的过时
   「默认 `../execution_outer_v1`」描述已随第 2 项裁定同批订正（描述性措辞，
   实际默认值本为绝对路径 L54）。

### 复核 4 — P7(`official_noninterference`) 语义边界（据实登记，非缺陷）

| 形态 | `--official` | P7 | 说明 |
|---|---|---|---|
| 未提供 | — | **FAIL** | `official 文件必备 (outer) — 未提供`；注记「official 缺失即 fail 不 skip (G12 生产态)」⇒ fail-closed ✓ |
| 提供但不存在 | `../no_such_official.csv` | **FAIL** | 明确报错，不静默通过 |
| 提供且存在、执行未改动它 | `docs/execution_protocol_v1.2.json`（代用探针） | **GREEN** | `before == after`（sha 前后一致）⇒ 该门语义 = **非干扰性**（执行不得改写 official 输入），**不验真实性与内容** |

- 推论：P7 单独变绿**不等于** official 输入已获授权或为真；**真实性绑定**承载在步骤 1 的输入清单回填
  （P5/P6 按清单哈希逐项核）与 A1/A2 授权链上 ⇒ 授权后须以清单钉值核 official 文件，不得以「P7 GREEN」当输入合规证据。
- 同批确认：步骤 0 命令省略 `--official` 不属假绿方向——它使 P7 **FAIL** 而非 skip，与「缺 `--scope outer`
  落 synthetic 默认 rc=0」（复核 1）性质不同。

- 收口统一（证据包目录是否迁入执行输出根）维持**授权后执行序**设计项，授权前零改动。本登记（复核 1-4）即完成「E6 复核」要求；
  其中复核 3 第 2 项（代码归一化）已由裁定批准并落地，触发本轮候选包 v3 换代（见文首「活动候选包」），不再是待裁决项。
