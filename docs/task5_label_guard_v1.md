# 标签运行期哨兵 v1（方案 (c) 折中）· 设计与边界

- 裁定依据：用户裁定 2026-10-01「裁定一：标签隔离选 (c) 折中加运行期哨兵」
- 变更前基准锚点：`52d34a43ce0b6698fcb4c26292d14dbdb4eec20d`
- 本件性质：**治理与工程加固**。不改变模型数值路径，不产生新 batch 授权，
  不解封 holdout/final，不执行 outer/final/云 replay。
- (b) 物理分文件**未授权实施**；重新申请条件见 §7。

## 1. 堵的是哪个缺口

R8-2（dev 派生隔离）、R18-3（件身份/在册/内容核验）、R19（注入即在册门）
已构成强内容隔离，但那不是**物理隔离**：同进程代码仍可绕过 `load_panel()`
直接打开原始 `panel_train/y_ret_1d.parquet`。哨兵把这个剩余缺口从
「开发纪律」升格为**可机检的运行期拒绝**，且完全不移动标签文件。

## 2. 强制语义（逐条对应裁定 §哨兵的强制语义）

### 2.1 只在受保护进程中强制启用（显式状态，不猜）

唯一启用条件：`CERTALPHA_LABEL_GUARD == "1"`（`== "1"` 之外一律关闭）。
启用时四件套必须齐备，缺一即 **fail-closed**（拒绝激活，不"尽力而为"）：

| 变量 | 含义 |
|---|---|
| `CERTALPHA_LABEL_GUARD=1` | 唯一启用开关 |
| `CERTALPHA_LABEL_SCOPE_END` | 阶段作用域上界（既有约定） |
| `CERTALPHA_LABEL_FILE` | 唯一允许打开的标签件 = 已核验 scope 件（既有约定） |
| `CERTALPHA_BATCH_DATA_MANIFEST` | 在册批次数据清单（既有约定） |

受保护角色（裁定清单）：formal inner 训练 / nested inner·outer 训练子进程 /
factor selection / fusion inner selection / replay worker / 未来真实 outer
apply 的模型输入阶段。实现上由**父进程注入**（见 §4），子进程不得自行开关。

### 2.2 原始完整标签禁止打开

禁止对象至少含 `task5_data/panel_train/y_ret_1d.parquet`，并同规则覆盖
`panel_test/` 下的 `y_*.parquet`。路径判定 = `resolve()` + `normcase`
（消 `..`、相对段、symlink、junction、大小写与分隔符差异），
**不做**前缀预筛、**不以**文件名为唯一依据。

> 实测教训（本轮）：初版为实现"廉价短路"按字面串预筛，结果
> `TMP/jdir → panel_train` 的 junction 路径被漏判（字面路径里没有
> `panel_train`）。预筛本身就是绕过口 —— 已删除，判定一律走 canonical。

不越权：`panel_*` 目录里的 `close/vol/amount/flag_limit_*` 是**特征件**，
哨兵不得拦（否则受保护链会在第一次 `_restore_timeline` 就死）。
标签判定规则因此是「目录 + canonical 路径」两半的组合，而非整目录封锁。

### 2.3 唯一允许的标签件 = 已核验 scope 件（哨兵不取代既有检查）

打开前仍须完成 R18-3 全套：件位于批准数据根、在 batch data manifest 中登记、
文件 SHA 一致、sidecar schema 正确、sidecar 中产物 SHA 一致、行数一致、
scope_end 一致、最大日期不超上界、父 dev 标签身份一致。
哨兵与它们是**两层**：哨兵挡"绕过读入口的直读"，既有检查挡"件被替换/未登记"。

### 2.4 派生阶段与消费阶段分离（禁止同进程临时关哨兵）

```mermaid
flowchart LR
    A[可信派生构建阶段<br/>guard 未启用] --> B[生成 dev/scope 标签]
    B --> C[写 sidecar 和 data manifest]
    C --> D[重新打开并核验 SHA/行数/日期]
    D --> E[启动受保护训练子进程<br/>guard=1]
    E --> F[只允许 scoped 标签]
```

落点：`ensure_dev_labels()` 在 guard=1 时直接拒绝（派生需读原始标签，
必须由可信父进程先行完成）；`task5_ml.py` 的"临时派生 scope"分支同样拒绝。
运行期另有 `assert_guard_intact()`：进程曾以受保护角色激活而开关被改回，
即报错；并有静态测试禁止生产模块写开关或调用测试用重置。

### 2.5 违规 fail-closed

抛出专用错误 `LabelRawAccessDenied`，错误码 **`E_LABEL_RAW_ACCESS_DENIED`**；
模型训练不得继续、不得写预测、不得写 score、不得把该运行登记为成功
（合成测试 T16 断言"被拒后无预测产物落盘"）。

### 2.6 日志不泄漏标签内容

安全事件（`.runtime/security/label_guard_events.jsonl`，`CERTALPHA_LABEL_GUARD_EVENTS`
可改路径）只落白名单字段：`ts / event / code / role / phase / pid / path_class /
path_rel（相对化，非绝对路径）/ scope_end / manifest_sha256 / code_head / reason`。
不落标签值、样本内容、数据切片（合成测试 T15 断言键集与路径相对性）。

### 2.7 测试全部使用临时合成文件

`tests/test_label_guard_runtime.py`（17 例，RC=0，`17/17`）：
①直开原始标签 ②相对路径逃逸 ③`..` 穿越 ④junction→原始标签 ⑤改名未登记件
⑥侧车 SHA 错 ⑦scope 上界超出 ⑧清单未登记/自校验失配 ⑨合法 scope 件成功
⑩guard 关时可信派生可工作 ⑪不得自行关哨兵（运行期+静态）⑫事件不泄标签
⑬被拒后无产物 ⑭特征件不被越权拦 ⑮状态不齐 fail-closed ⑯审计钩子幂等
⑰越界行值为 NaN（内容不越界）。
全部在 `TMP` 合成数据树上跑（`CERTALPHA_TASK5_DATA` 指向临时根），
不读真实 final-val/holdout 标签、不触生产数据树、不写仓内。

## 3. 实现落点

| 文件 | 改动 |
|---|---|
| `certalpha/label_guard.py`（新） | 哨兵核心：状态判定 / canonical 判定 / 审计钩子 / 激活 / 安全事件 |
| `certalpha/task5_masks.py`（协议登记面） | 三处标签读点前置判定 + `ensure_dev_labels` 派生拒绝 + `allow_holdout_labels(True)` 拒绝 + 文档措辞更新 |
| `scripts/task5_ml.py`（协议登记面） | `main()` 显式激活；scope 派生点拒绝 |
| `scripts/task5_nested.py`（协议登记面） | 受保护训练子进程随在册清单一同注入 `CERTALPHA_LABEL_GUARD=1` |
| `scripts/task5_select_arms_v2.py` | `main()` 显式激活（因子选择 = 受保护角色） |
| `scripts/task5_preflight.py` | 治理子进程环境净化清单加 `CERTALPHA_LABEL_GUARD`（与 R16-9 同纪律） |
| `tests/test_label_guard_runtime.py`（新） | 合成安全测试 17 例 |

拦截面有两层，缺一不可：**审计钩子**（Python `open` 事件，进程级）
+ **读入口前置判定**（`check_label_read`，调用点级）。

## 4. 启动者契约

- **父进程（可信、guard 关闭）**：派生 dev/scope 件 → 写 sidecar → 登记
  batch data manifest → 才可启动受保护子进程。
- **子进程（guard=1）**：只准读 `CERTALPHA_LABEL_FILE` 指定件；
  缺件/未登记/哈希不符/越界一律 fail-closed。
- **非正式/合成链**（无在册清单）不注入开关 ⇒ 既有行为完全不变
  （受保护开关随在册清单走，二者同生共死）。

## 5. 协议换代声明（不得伪装成"仅文档变化"）

本次改动了**批次协议登记面 11 件中的 3 件**（`certalpha/task5_masks.py`、
`scripts/task5_ml.py`、`scripts/task5_nested.py`）⇒ **批次协议清单哈希随代码变化**，
这是机械换代，不是文档变更：

- protocol hash 变化 **不产生**新的 batch 授权；
- protocol hash 变化 **不解封** holdout/final；
- 旧批次台账作为历史保持不回写（只增不改）。

## 6. 已知边界（如实记录）

1. **原生库绕过**：审计钩子拦的是 CPython `open` 事件；`pyarrow` 等原生库
   若绕过 CPython 文件 API 直读，钩子拦不住。补足手段是消费侧的
   `check_label_read()` 在调用点先行拦截 —— 这不是"已解决"，是"两层里的
   第二层在兜"。
2. **改名复制件**：内容同、名字不同、放在非标签目录的复制件，无法由名字识别。
3. **其他物理形态**：硬链接、内存映射等未覆盖。

## 7. 重新提交 (b) 物理封印的条件（裁定原文）

1. holdout/final 即将解封；
2. 项目要在不可信云主机上运行；
3. 多用户或共享服务进程可以访问仓库；
4. formal worker 无法通过运行期哨兵可靠限制原始路径；
5. 安全测试发现 native library 能绕过当前哨兵；
6. 比赛审计明确要求原始 holdout 标签物理不可挂载。

届时必须把物理分离作为一次**独立 protocol migration**，不得混入模型优化批次。

## 8. 本轮验证证据

- 哨兵合成测试：`17 / 17`，RC=0。
- 回归（哨兵零副作用）：`test_r14_audit_fixes.py` 18/18、
  `test_r15_governance_fixes.py` 20/20、`test_r18_evidence_chain.py` 57/57、
  `test_r19_preflight_gate.py` 39/39、`test_task5_masks.py` 22/22。
- 全量两次独立运行与证据重建见 Commit C 链（终局 exact-head 清单）。
