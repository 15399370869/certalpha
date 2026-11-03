# 探索轨 / 确证轨技术隔离 v2

## 强制边界

探索轨运行由 API 自动登记为 `exploratory`，冻结最大试验次数和已查看窗口；每次运行在哈希链注册表中追加 `entry` 与 `exploration_trial`。预算耗尽直接拒绝。探索产物不因文件名、目录名、页面标签或人工改名而获得 OOS 身份，正式因子池只接受带有效确证合同和入口事件的候选。

确证轨只能接受执行前冻结的合同。API 请求必须带 `hyp_id`、`contract_sha256`、合同内预分配的 `run_id` 与一次性 `holdoutToken`。表达式、方向、股票池、日期、预处理、成本、阈值、种子、代码/数据/协议指纹和知识来源归因全部从冻结合同读取；请求体中的临时修改不参与执行。

合同还必须显式选择 `confirmation_pit_strict` 或 `confirmation_snapshot_padded`，系统会把实际 Orchestrator 配置展开为完整 `runtime_protocol`，包括标签时点、缩尾与中性化、四类成本参数、进出场可交易性、股票池 mask、预筛/DSR/holdout 阈值、参数族、完整管道前视检测和随机种子。其 64 位哈希写入 `execution.runtime_protocol_sha256`。合同中任何同名声明与真实 profile 不一致，预注册就会拒绝；运行时会再次独立展开并核对，防止“合同写了一套、程序跑了另一套”。正式数据若不具备所选 profile 要求的 PIT 类型或按日 mask，确证失败关闭，不会静默降级。

确证任务由 `scripts/confirmation_worker.py` 独立子进程执行。worker 依次验证：注册表哈希链、最新合同、run ID、真实文件指纹证书、完整 `knowledge_model`、页级 PDF 重提取引文、人工复核哈希链、holdout capability 全哈希钉值、一次性账本未燃烧。随后写入 `AUTHORIZED → STARTED`，在独立选择审计日志登记 holdout view，再启动普通计算子进程。普通 `_ws_run_factor.py --mode confirm` 未经 worker 会在读取数据前拒绝。

结果写入 `sealed_confirmation_result_v1.json`，采用 `O_EXCL` 只创建一次，并把结果 SHA-256 追加到双轨注册表。能力账本再追加 `PUBLISHED → CONSUMED`。同一 token、run ID、合同版本或结果路径均不可重放或覆盖。修改任何协议字段必须冻结新合同并使用新 run ID。

## 操作顺序

1. 使用 `scripts/fingerprint_run.py` 生成并复核代码、数据、协议证书。
2. 准备包含 14 个治理字段以及 `execution`、`fingerprints.certificate_path`、`fingerprints.data_root`、`holdout_authorization`、`knowledge_model`、`knowledge_context` 的合同 JSON。`knowledge_context.page_stores` 把每个 `paper_id` 绑定到项目内页级侧车相对路径，`knowledge_context.nli_models` 把每个金融 NLI `model_id` 绑定到项目内模型目录，`knowledge_context.human_review_ledger` 绑定人工复核账本；AI/工程节点也必须逐项归因。`execution` 至少包含 `mode=confirm`、`profile`、数据源、股票池和起止日期；运行协议哈希及由 profile 决定的参数由预注册工具绑定，已有矛盾值会被拒绝。
3. 在环境变量 `CERTALPHA_HOLDOUT_TOKEN` 中放入随机 token，运行 `scripts/preregister_confirmation.py`。注册表只保存 token 的 SHA-256。
4. 调用 `POST /api/workspace/runs`，body 中 `kind=confirm`；factor 仅提供合同身份，token 位于顶层 `holdoutToken`。
5. 以 `sealed_confirmation_result_v1.json`、双轨注册表 `result_published` 事件、一次性能力账本和 selection audit 四者联合验收。

API 示例（`holdoutToken` 仅随本次请求存在，不写入任务封套、报告或历史）：

```json
{
  "kind": "confirm",
  "factor": {
    "hyp_id": "CONF-20261018-001",
    "contract_sha256": "<64位合同哈希>",
    "run_id": "confirm-20261018-001"
  },
  "holdoutToken": "<至少24字符的一次性随机值>"
}
```

验收脚本：

```bat
.venv\Scripts\python.exe scripts\dual_track_runtime_selftest.py
.venv\Scripts\python.exe tests\test_dual_track_gate.py
.venv\Scripts\python.exe tests\test_execution_ledger_concurrency_gates.py
```

三者分别验证双轨隔离/不可覆盖、预注册合同与入池门禁、一次性授权在并发情况下只有一个执行者成功。直接运行 `_ws_run_factor.py --mode confirm`、`d3_confirmation_run.py` 或 `d3_holdout_run.py` 均应在读取 holdout 前失败。

## 信任边界

本实现阻止网页、普通回测入口和主对话流程绕过合同直接产生确证证据。它不是操作系统级沙箱：拥有项目目录写权限并能任意修改 Python 源码的管理员仍能破坏本机程序。云端正式运行应把 worker 放入独立服务账号或容器，只给它冻结输入的只读权限、结果目录的仅新增权限和一次性 secret；主网站账号不得拥有 worker 镜像、冻结合同和 holdout 数据的写权限。
