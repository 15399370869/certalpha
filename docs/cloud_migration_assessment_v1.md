# R11「云仅换硬件」云迁移评估单 v1

- 状态：**设计 + 静态核验 + 纯合成干跑**（本单不得被引用为任何运行授权）
- 证据头：`52d34a43ce0b6698fcb4c26292d14dbdb4eec20d`（本轮变更前 exact-head 基准）
- 裁定依据：用户裁定二（2026-10-01）—— 批准编制本单；**未**授权上传真实数据、启动云实例、云 replay、消费 batch5、正式 outer apply、outer score、读取 holdout/final、修改冻结模型配方、生成新的性能数字
- 本单工作必须停在状态机 `RUN_AUTH_PENDING`，不得进入 `CLOUD_RUN`

## 0. 效力声明

**通过本单仅表示**：同一冻结计算可以被机械地迁移到另一硬件环境，且迁移过程有数据身份与回传验证设计。

**不表示**（逐条）：batch5 已获批 / 云 replay 已获批 / 云结果可以进入 canonical ledger / fold1 divergence 已解决 / 新 outer 可以评分 / holdout-final 可以解封。

---

## A. 驱动层改写清单（白名单）

原则：**允许改的是"怎么跑"，不允许改的是"跑什么"。** 每一项都必须满足"不改变数值路径"。

| 文件/接口 | 修改原因 | 是否改变数值路径 | 输入 SHA 影响 | 输出 SHA 影响 | 验证方法 | 回滚方法 |
|---|---|---|---|---|---|---|
| 解释器调用（各驱动脚本内 `PY` 常量与 `.venv` 假设） | Windows 虚拟环境 → Linux 解释器 | **false** | 无（输入仍按 SHA 校验） | 无（清单内路径字段需归一化，见下行） | 静态 diff + 合成双跑 | 恢复冻结驱动件 |
| 路径分隔与盘符（`D:\...` → 挂载点） | 平台卷布局差异 | **false** | 无 | 允许：清单中**路径字符串**字段变化，但成员 SHA 集合必须不变 | 内容树 SHA + 成员集合比对 | 恢复冻结驱动件 |
| 工作目录/临时目录（`.runtime/`、`Temp`） | 平台临时空间 | **false** | 无 | 允许：临时路径字段 | 清单字段白名单比对 | 恢复冻结驱动件 |
| 环境变量注入（`PYTHONUTF8`、`PYTHONIOENCODING`） | 编码一致性 | **false** | 无 | 无 | 双跑逐字节 | 移除注入 |
| `PYTHONHASHSEED` | **保持现状，不得引入变化** | **false（且禁改）** | — | — | 双跑逐字节 | — |
| 日志目录与轮转 | 平台日志挂载 | **false** | 无 | 无（日志不入哈希面） | 静态 diff | 恢复冻结驱动件 |
| worker 编排（保持与本地**同序**） | 平台执行方式 | **false** | 无 | 无 | 步骤序列 diff | 恢复冻结驱动件 |
| 上传/下载/校验包装 | 传输通道 | **false** | 无 | 无 | 传输前后包 SHA + 内容树 SHA | 停止使用包装 |
| timeout / retry / 断点续传 | 平台稳定性 | **false** | 无（重试必须幂等，不得改变输入身份） | 无 | 重试幂等合成演练 | 恢复冻结驱动件 |
| 云主机硬件描述采集 | 记录执行环境 | **false** | 无 | 允许：硬件描述字段 | 与本地字段白名单比对 | 停止采集 |
| ZIP 时间戳归一化（非语义性） | 容器可复现性 | **false** | 无 | **容器 SHA 可变**，内容树 SHA 不变 | 见 B 节规则 | 关闭归一化 |
| 输出收集与本地验证 | 回传与验收 | **false** | 无 | 无 | 回传链核验（B 节） | 停止收集 |

**禁止变化（逐条，不得触碰）**：因子代码；标签构造；split；inner/outer 窗口；模型类型；超参数；seed；LightGBM 确定性参数；CatBoost 线程参数；样本权重；排名标签；特征集合；C01–C12；representative selection；scorer；lambda/beta/band；official normalization；input data content；batch identity；protocol manifest；一次性 score 语义。

---

## B. 数据 SHA 核验协议

### B.1 身份链（11 环，任一环不得跳）

```
本地冻结源文件 SHA
 → 导出包成员 SHA
 → 导出包 content-tree SHA
 → 上传前包 SHA
 → 云端接收后包 SHA
 → 云端解包成员 SHA
 → 云端运行输入 manifest SHA
 → 云端输出成员 SHA
 → 回传包 SHA
 → 本地接收后包 SHA
 → 本地解包成员 SHA
```

### B.2 必须分别处理的差异类别

ZIP 容器 SHA；解包内容树 SHA；单文件 SHA；文件大小；成员集合；路径安全；重复成员；绝对路径；`..` 穿越；symlink/junction；ZIP 时间戳与排列顺序差异。

### B.3 判定规则（硬性）

**容器 SHA 不同但内容树相同 ⇒ 只能解释为容器元数据差异**（时间戳/排列等），**不得**宣称整包逐字节一致。反之，内容树 SHA 不同 ⇒ 一律判为 FAIL，不得降级解释。

### B.4 合成干跑实测记录（2026-10-01，纯合成，零真实数据）

| 场景 | 观测结果 |
|---|---|
| 同成员、ZIP 时间戳相隔 2 秒 | 容器 SHA `a0aaf0c8675273e7…` vs `8d7a640b04759567…`（**不同**），字节长度相同；内容树 SHA `a55a9a9d9978a0be…`（**相同**）⇒ 判为容器元数据差异 |
| 干净包筛查 | `[]`（无问题） |
| 重复成员 | `DUPLICATE_MEMBER:dup.txt`（7 条目 → 去重 6） |
| 相对路径穿越 | `PATH_TRAVERSAL:../escape.txt`、`PATH_TRAVERSAL:sub/deep/../up.txt` |
| 绝对路径成员 | `ABSOLUTE_PATH:/abs.txt` |
| symlink 成员（S_IFLNK 外部属性） | `SYMLINK_MEMBER:link_to_raw.parquet` |

> 结论：B.2 列出的全部差异类别在合成样件上均可机检；上述筛查为**未提交的临时核验脚本**产出（本单不含工具代码——工具化属另一批授权）。

---

## C. 双世界同步协议

### C.1 两个世界（固定）

1. **本地验证世界**（本机；唯一账本与证据权威）
2. **云端执行世界**（仅执行；不得持有 canonical 账本）

### C.2 两边必须使用的同一份不可变输入身份（8 项）

`protocol SHA` / `code manifest SHA` / `requirements.lock SHA` / `data manifest SHA` / `batch hash` / `fold id` / `seed & determinism contract SHA` / `driver version SHA`

任一项不齐或不等 ⇒ 状态机停在原地（fail-closed），不得以"人工确认"跳过。

### C.3 状态机（含硬停止点）

```
PACK_FROZEN → LOCAL_VERIFY → CLOUD_STAGED → CLOUD_HASH_VERIFIED → CLOUD_READY
  → RUN_AUTH_PENDING → (另行授权) CLOUD_RUN → RETURN_STAGED → LOCAL_RETURN_VERIFY
  → ACCEPTED | QUARANTINED
RUN_AUTH_PENDING → STOPPED（未授权）
```

**本次工作必须停在 `RUN_AUTH_PENDING`。** 处于该状态时：无云端执行、无真实数据上传、无账本写入。

### C.4 状态文件设计（建议）

- 状态文件与转移日志分列：`cloud_sync_state.json`（当前状态 + 每项身份哈希 + 每件证据 SHA）+ 只追加的转移日志；
- 每次转移必须落：发起方、证据 SHA、身份 8 项的当前值、前序状态；
- **本地侧职责**：打包冻结 + 身份核对 + 回传核验 + 账本写入（唯一写入方）；
- **云端侧职责**：解包核验 + 运行 + 输出打包；**不得**写 canonical 账本、不得产生判词。

### C.5 与既有坑位的对接（来自本项目实测）

- 上传默认落当前目录（常为 `/gemini/code`）；数据包必须落批处理认可的卷，否则脚本 SHA 门直接退出（表现为"缺件"）；
- 同目录残留的切尾坏件与原包**同尺寸不同 SHA**，肉眼不可辨 ⇒ 收包前必须过 SHA 门，坏件改名隔离；
- 平台实例无 docker 入口 ⇒ 只走审批后的平台入口，用后登出不留凭证。

---

## 验收标准

本单通过 = 同一冻结计算可被机械迁移 + 迁移过程有数据身份与回传验证设计。

本单通过 ≠ 任何运行授权（见 §0 效力声明逐条）。

## 后续动作（每条都需另行裁定）

1. 将 B 节核验协议工具化（独立脚本 + 合成测试）——属代码变更，须另批授权；
2. 若要在云端真跑：启用 C 状态机并申请 `RUN_AUTH_PENDING → CLOUD_RUN` 的专门授权；
3. 若平台要求改动任何冻结配方件 ⇒ 立即停止迁移，回到本地单世界执行。
