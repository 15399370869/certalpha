# RRB-v1 落地设计 — audit_schema / run_audit / verify_run（接口级, 2026-10-07）

> 依据用户贴文《RRB-v1 可复现运行证据包》。本文件是第 1–2 阶段施工图，
> 按【设计决策 / 接口 / 数学 / 坑 / 预注册验收判据】五要素写。
> 施工窗口：全量回归绿 + commit D 封存之后（被测源码冻结期内不动）。

## 0. 总设计决策

1. **写侧与验侧分离**：`run_audit.py` 只写、`verify_run.py` 只读；
   verify 绝不 import 运行态内存（不 from ResearchRunner 取任何东西），
   运行程序自身永远不能把 `verify_report.json` 写成 PASS。
2. **run_spec 单一事实源**：所有参数只从 `run_spec.json` 读；
   页面/环境变量/代码默认值只能**填充** run_spec 创建前的空位，运行开始后一概不读。
   改日期/表达式/池/数据源/标签/阈值/成本/中性化/种子 ⇒ 必须新 `run_id`。
3. **裁剪原则（5 天窗口）**：第 1 阶段全做 + 第 2 阶段做事件链与复算；
   replay 只做"同参双跑"原语、签名/RO-Crate/OCI 不做；
   等级展示诚实：未做 replay 绝不显示 L2。
4. **性能分档**：prescreen=light、confirm=standard、certified=full（贴文第十九节）。
   本 5 天默认 light+standard，full 只留接口。

## 1. `certalpha/audit_schema.py`

### 设计决策
全部 dataclass + `SCHEMA_VERSION` 常量；JSON 序列化统一走本模块的
`canonical_json()`（规范 JSON：键排序、UTF-8、禁 NaN/Infinity、无多余空格、
浮点用 `repr` 最短往返），**哈希链与工件 SHA 都只认 canonical_json**。

### 接口
```python
SCHEMA_VERSION = {
  "run_spec": "rrb-run-spec-v1", "event": "rrb-event-v1",
  "code_manifest": "rrb-code-manifest-v1", "data_manifest": "rrb-data-manifest-v1",
  "environment": "rrb-environment-v1", "verification": "rrb-verification-v1",
  "warning": "rrb-warning-v1",
}
def canonical_json(obj) -> bytes          # 排序键/禁NaN/最短浮点
def sha256(b: bytes) -> str               # 64 hex 小写

@dataclass RunSpec          # 字段=贴文第四节全集(factor/data/label/preprocessing/
                            # evaluation/cost/randomness/execution + run_id/
                            # project_profile/purpose/created_at)
@dataclass AuditEvent       # seq/timestamp/monotonic_ns/stage/event/status/
                            # payload/prev_event_sha256/event_sha256
@dataclass WarningRecord    # code/severity(material|minor)/stage/message/effect/
                            # acknowledged
@dataclass CodeManifest     # git(commit/branch/dirty/dirty_paths)+entrypoint+files[]
@dataclass DataManifest     # source+files[](实际读取)+derived_data[]
@dataclass EnvironmentManifest
@dataclass VerificationReport  # 只由 verify_run 生成
```

### 数学（哈希链）
```
event_sha256(0)   = sha256(prev= "0"*64 || canonical_json(event[0] 去掉 event_sha256))
event_sha256(i)   = sha256(prev= event_sha256(i-1) || canonical_json(event[i] 去掉 event_sha256))
```
链可发现：删事件/换序/改值/截断/拼接（任一环节变动 → 后继全断）。

### 坑
- **块缓冲**：本项目已实测 stdout 尾部 0 字节≠卡死（今天回归亲历）——
  日志必须逐阶段 flush，且看门狗用 CPU 双采样判活（见 Temp/run_all_watchdog.py）。
- Windows 路径大小写/反斜杠 → manifest 内路径一律存**相对数据根的 POSIX 形式**。
- `timestamp` 用带时区 ISO8601（Asia/Shanghai），`monotonic_ns` 只用于排序不入哈希比较。

### 预注册验收判据
- `canonical_json` 黄金向量 3 条（含中文、含浮点、含嵌套）SHA 固定写入测试；
- 链测试：删中间事件/调序/改 payload 任一字段 → verify 必 FAIL；
- NaN/Infinity 注入 canonical_json → 抛 ValueError（不是静默 `null`）。

## 2. `certalpha/run_audit.py`

### 设计决策
一个 `AuditRun` 上下文把"目录创建/事件/检查点/工件/告警/状态"全收口；
**状态文件原子替换**（tmp + `os.replace`）；失败/取消也必须走 `finalize_failed_run()`。

### 接口
```python
ctx = AuditRun.create(run_spec: dict, base="certalpha_runs/audited",
                      mode="light|standard|full") -> AuditRun
ctx.event(event: str, stage: str, status="ok", payload=None) -> None
ctx.bind_code()          # git commit/branch/dirty + 协议面文件 sha（非 git 的用文件SHA）
ctx.bind_environment()   # python/平台/关键包版本/线程数
ctx.stage(name): ContextManager   # 进入/退出各发一个事件, 异常自动记 exception 事件
ctx.audited_read_parquet(path, **kw)  # 审计读取钩子: 记 path/sha/size/rows/cols/date范围
ctx.warning(code, severity, stage, message, effect) -> None   # material 且正式模式 → 抛
ctx.artifact(name, obj|path)    # parquet/csv/json 落 artifacts/ + 入 artifact_manifest
ctx.checkpoint("03_factor_computed", {...})
ctx.finalize(status="completed", result={...})     # 成功或失败同一出口
ctx.finalize_failed_run(terminal_reason, last_completed_stage, failed_stage,
                        recoverable, partial_artifacts, traceback_text)
```

### 事件清单（贴文第八节 24 个必记, 本阶段接线到 runner 阶段）
`run_created run_started code_bound environment_bound data_file_opened data_loaded
universe_built label_scope_applied factor_computed factor_evaluated
lookahead_probe_started lookahead_probe_completed tradability_mask_applied
winsorization_applied standardization_applied neutralization_applied
daily_metrics_computed fold_metrics_computed costs_computed gate_evaluated
artifact_written run_completed bundle_finalized`
（`verification_started/completed` 由 verify_run 写）

### material warning 阻断表（正式确认模式 = 直接拒；dev 模式放行但降级上限 L1）
| code | 触发 |
|---|---|
| SIZE_PROXY_USED | 中性化用成交额代理市值 |
| VOLUME_FOR_AMOUNT | volume 代替 amount |
| SOURCE_FALLBACK | wind→static / static→demo 自动切换 |
| COST_ZERO_ASSUMED | 成本字段缺失按零 |
| INDUSTRY_DROPPED | 行业缺失静默跳过中性化 |
| PIT_UNIVERSE_FALLBACK | PIT 池缺失用当前成分 |
| MODEL_SWITCHED | 模型失败静默换模型 |
| THREAD_NONDETERMINISM | 多线程不确定仍继续 |

### 坑
- 事件写入用 **append + 每行 flush**（崩了也不丢链尾）；
- `run_spec.json` 运行后只读——写权限在创建时即从句柄上移除（open 后不持有写句柄）；
- 临时目录被杀 → `status.json` 需容忍缺失（verify 判"格式错误"退出码 2）。

### 预注册验收判据
- 跑一条真 run → 目录结构逐项存在（贴文第三节清单）；
- 中途 kill 进程 → 仍有 `status=failed/cancelled` + 最后 checkpoint + 链尾完整；
- `run_spec` 运行中被外部修改 → verify FAIL（退出码 2/6 视层级）。

## 3. `scripts/verify_run.py`

### 设计决策
独立进程、只读目录、三级递进（integrity→recompute→replay）；
**报告只在核验器产生且哈希有效时页面显示"已验证"**，否则"运行完成，尚未独立验证"。

### 接口
```
python scripts/verify_run.py --run-dir <dir> --level integrity|recompute|replay
       [--data-root D:\...] [--json-out verification/verify_report.json]
退出码: 0=PASS 1=结果不一致 2=格式错误 3=数据不可用 4=环境不满足
        5=签名失败 6=未声明降级 7=前视/标签作用域违规
```
检查项（verify_report.checks, 贴文第十二节）：
V01 结构 / V02 工件哈希 / V03 事件链 / V04 代码版本 / V05 数据版本 /
V06 指标复算(max_abs_diff) / V07 完整重放 / V08 无隐式降级。

### 数学（复算）
- `rank_ic_t = spearman(factor_t, label_t)`（pairwise_drop, 截面 n≥20）；
- `icir = mean(rank_ic) / std(rank_ic, ddof=1)`；
- `coverage = 非空(factor∧label) / eligible_universe`；
- `turnover = 0.5 * Σ|w_t − w_{t−1}|`；
- 比较：`报告值 == 复算值`，绝对容差 **1e-12**（显示舍入不参与）；
- 指标定义全部来自 `parameter_manifest.json` 的机器字段
  （`metrics.icir.formula` 等），页面不得从自然语言抽数。

### 坑
- parquet 比较"规范化后逐值"（列序/索引先对齐再比）；
- 时间戳与 run_id 忽略/建立父子关系；
- 3=数据不可用 与 6=未声明降级 是**不同码**——Wind 商业数据缺失时返回 3，
  绝不能伪装成 PASS 或混入 6。

### 预注册验收判据（攻击测试, 全部必须 FAIL）
改 run_spec / 改 code_manifest / 改 data_manifest / 删事件 / 调序 /
改最终报告 / 换 parquet / 截断 stdout / failed 改 completed / demo 改 real /
改 IC / 改 ICIR / 改 coverage / 改 gate → 退出码 1 或 2 或 6（按层级）；
正常包 → 0。攻击测试本身入库为 `tests/test_rrb_attacks.py`。

## 4. 施工顺序（回归绿后）

1. `audit_schema.py` + 黄金向量测试（半日）
2. `run_audit.py` + `_ws_run_factor.py` 阶段事件接线 + workspace_server
   （校验冻结 run_spec → 建审计目录 → 完整 stdout/stderr → finalize → 自动 integrity）（1 日）
3. `verify_run.py` integrity + recompute + 攻击测试（1 日）
4. 前端证据页（等级徽标/检查表/下载/复制命令）（半–1 日）

任何一步要改 `scripts/` 与 `certalpha/` ⇒ 该批次末尾重跑全量回归并 commit 封存。
