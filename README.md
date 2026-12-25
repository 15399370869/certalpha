# CertAlpha — AI 驱动的纪律化因子挖掘工作台

面向 A 股的因子挖掘与验证系统。LLM 产出可被证伪的研究假设，受限 AST 把假设编译成表达式，前视检查、覆盖度、预筛、DSR/PBO 全检、一次性封存终审和入池去重逐层裁决，全过程写入不可变试验台账；本地研究工作台把这条链路、证据台账、行情工具和模拟交易放在同一个 Web 界面里。

本仓库**只含源码、冻结协议与回归测试**：数据（`data_csmar/`、`data/pku_csmar*`）、运行产物（`certalpha_runs/`）、前端构建产物（`webapp-ui/dist/`）和 `node_modules/` 都不入库。

## 当前状态（2026-12-25）

- 已移除 **HMM 市场状态观察**（`certalpha/hmm_label_protocol.py`、`hmm_market_observer.py`、`scripts/observe_hmm_market.py`）与 **D2 每日输入/打分流水线**（`certalpha/d2_*`、`certalpha/close_market_inputs.py`、`daily_pipeline*.py`）。
- 随之移除依赖它们才能运转的 **收盘自动化编排**（`certalpha/close_automation.py`、`close_index_source.py`、`scripts/publish_hmm_current.py`、`webapp-ui` 的 `CloseAutomationPanel` / `MarketStateTable` / `DailyPipelinePanel`）以及永远处于 `BLOCKED` 的 MVO 阶段；对应的 `/api/workspace/close-automation*` 与 `/api/workspace/data-contracts` 路由一并下线。
- 保留并接替原有职责的部分：数据刷新由 `certalpha/market_scheduler.py` 承担，前向跟踪由 `certalpha/history_forward_validation.py` 与 `certalpha/factor_forward_accounts.py` 承担。
- 公式回看窗口计算从退役的 D2 装配层抽出为 `certalpha/formula_history.py`（`history_requirement`），由前向账户与前向窗口继续调用，不再依赖任何模型层。

## 核心闭环

| 阶段 | 主要代码 | 作用 |
|---|---|---|
| 假设生成 | `certalpha/hypothesis_engine.py`、`hypothesis_quality.py`、`hypothesis_alignment.py` | 把研究意图变成带条件的可证伪假设 |
| 表达式编译 | `certalpha/spec.py`、`formula_validation.py`、`tsfresh_formula_dsl.py` | 受限 AST 编译，拒绝白名单外的算子与字段 |
| 前视检查 | `certalpha/lookahead_v2.py`、`full_pipeline_lookahead.py`、`lookahead_certification.py` | 逐字段核验 PIT 可得时间，阻断未来信息 |
| 预筛与预算 | `certalpha/prescreen.py`、`prescreen_search.py`、`prescreen_calibration.py`、`prescreen_options.py` | 低成本裁剪候选，登记试验预算 |
| 统计闸门 | `certalpha/statistical_validation.py`、`fullcheck.py`、`factor_verdict.py`、`orchestrator.py` | DSR / PBO / 多重检验与裁决记录 |
| 台账与治理 | `certalpha/trial_ledger.py`、`search_governance.py`、`validation_center.py` | 不可变试验台账、搜索预算与治理口径 |
| 封存终审 | `certalpha/holdout.py`、`frozen_campaign.py` | 一次性封存期终审，跑过即作废 |
| 去重与稳健性 | `certalpha/factor_search/semantic_dedup.py`、`negative_controls.py`、`robustness_matrix.py` | 语义去重、负对照/安慰剂、扰动矩阵 |
| 准入与证据 | `certalpha/active_evidence.py`、`evidence_gate` 相关路由 | 只有 `status=ACTIVE` 的记录可进入成果出口 |

## 研究工作台

后端 `scripts/workspace_server.py`（单文件 HTTP 服务，按 `path == ...` 分支计 99 条 `/api/workspace/*` 路由，另有若干正则匹配的带 ID 路由），前端 `webapp-ui/`（React + Vite + Tailwind）。导航分三组：**研究**（AI 对话、自主研究、多因子组合、RAG 文章库）、**运行**（回测进程、模拟交易）、**数据与证据**（行情工具、历史结果）。

```cmd
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python scripts\workspace_server.py
```

浏览器打开 **http://127.0.0.1:8600**。

- AI 对话需要 BAI/OpenAI 兼容 Key：`scripts\workspace_server.py --key sk-xxx`（也可用 `--key-file` 或环境变量 `BAI_API_KEY`）。
- 不带 Key 时可走离线演示候选；演示候选不等于 CSMAR 研究结论。
- `--disable-schedulers` 只提供 API，不启动行情刷新、前向推进等周期任务；`--port` 改端口。
- 前端需先构建：`cd webapp-ui && npm ci && npm run build`，生成 `webapp-ui/dist` 后工作台才会托管页面，否则只有 API。前端校验：`npm run typecheck`、`npm run lint`，以及 `node --test src/lib/*.test.mjs`。
- 健康检查 `GET /api/workspace/health`，身份探测 `GET /api/workspace/identity`，概览 `GET /api/workspace/overview`。

## 因子挖掘

有界因子研究（只改动反转回看窗口；2019–2020 搜索、2021 复核；5 日持有、前 20 只等权、买卖成本 3/13 bp）：

```bash
python scripts/run_bounded_factor_research.py --out certalpha_runs/bounded_demo --proposer nearest
```

脚本读取 `data/pku_csmar_after_close_dev_v6`，离线运行、无外部调用；输出 `results.tsv`、`report.html`、`summary.json`、`verification.json`、`events.jsonl`。工作台侧的入口是导航里的“自主研究”与“多因子组合”。

## 数据层

正式 A 股数据源为 **CSMAR**，原始包与派生数据体积过大、不入库，需本地准备：

```cmd
.venv\Scripts\python scripts\build_pku_csmar_data.py --replace
```

- 原始层：`data_csmar/`，原始数据锚 `9e3dc5109b24dc84d24098f5dcadb558650cf4b32597e6cdd93fe01b42490afd`。
- 准备层：`data/pku_csmar/`（清单哈希 `fc9fbc4da0e8145ccff6d9e1d9e599029ce9a3d63ac0f1e70c5bcb073c96f571`，30 个价量/风险/流动性特征）与 `data/pku_csmar_after_close_dev_v6/`（有界研究报告使用的日频面板）。
- 入口：`certalpha.csmar_loader`、`certalpha.pit_data.get_panel(...)`；`certalpha.pku_data` 默认读 `data/pku_csmar_after_close_dev_v6/`（2018-01-02..2023-08-07，2023-08-08 起为保留期，不进入 `panel_train`）。
- 显式选择 `data_source=csmar` 时，数据缺失直接报错，不会降级为演示数据。
- `data_wind`、`wind_loader`、`CERTALPHA_WIND_*` 不是活动接口；旧 Task5 数据与运行模块已退役，不能作为 CSMAR 结果证据。

PIT 契约见 [docs/pit_data_layer.md](docs/pit_data_layer.md)，验证记录见 [docs/pit_data_validation_20261018.md](docs/pit_data_validation_20261018.md)。

## Docker

`Dockerfile` 为 Python 3.12-slim + `requirements.lock`，构建时把监听地址从 `127.0.0.1` 改为 `0.0.0.0`。

```bash
docker build -t certalpha:latest .
cd webapp-ui && npm ci && npm run build && cd ..
docker run -d --name certalpha-web -p 8600:8600 certalpha:latest
```

镜像不含数据与 `dist/`（`.dockerignore` 已排除 `data/`、`data_csmar/`、`certalpha_runs/`、`webapp-ui/dist`）；需要工作台页面和数据时，把构建好的 `webapp-ui/dist` 与本地数据目录挂载或复制进镜像。

## 验证

```cmd
.venv\Scripts\python tests\run_all.py
.venv\Scripts\python tests\test_pku_csmar_isolation.py
.venv\Scripts\python tests\test_csmar_loader.py
.venv\Scripts\python scripts\pit_data_selftest.py
```

`tests/run_all.py` 在执行前核对测试文件清单、源码哈希、依赖锁哈希和预期用例数（见 `tests/test_inventory.json`），纯 pytest 文件也会被显式收集，零测试退出不能冒充通过；只有在整体回归全绿后才可用 `--refresh-inventory` 重写清单。单个测试文件直接 `pytest` 可能因内部 `sys.exit` 报错，请走 `run_all.py` 或脚本方式。

## 目录

- `certalpha/`：因子合同、闸门、统计验证、PIT 数据层、台账与研究编排（470+ 个模块）。
- `certalpha/csmar_loader.py` / `pku_*.py`：CSMAR 原始装载与 PKU 派生数据、候选与选择逻辑。
- `certalpha/formula_history.py`：公式回看窗口需求计算（`history_requirement`）。
- `scripts/workspace_server.py`：研究工作台后端；`scripts/` 其余为数据构建、自检、挖掘与运维脚本。
- `webapp-ui/`：工作台前端源码，`dist/` 不入库。
- `profiles/`：CSMAR-only 冻结实验配置与活动证据注册表（`profiles/pku_certalpha/active_evidence_registry_v1.json`，只有 `status=ACTIVE` 的记录可进入完成率、排行榜、首页成果与确证合同）。
- `docs/`：协议、审计与历史记录；研究历史文档不随代码改动重写。
- `tests/`：活动回归测试与用例清单。

开发流程为 Explore → Plan → Implement → Commit，规约见 [docs/development_workflow.md](docs/development_workflow.md)。

## 已知边界

系统证明的是“候选按指定协议执行后尚未被证伪”，不承诺发现 alpha。历史结果只有在数据源、股票池、日期区间、预处理、成本模型、代码版本和协议版本一致时才可比较。旧 Task5 结果已撤销，不能用来支持当前 CSMAR 链的有效性。工作台概览里的 `dataRange` 读取的是演示用 HS300 快照，不反映 CSMAR 数据范围；`online_shadow*`、`kb_backfill_queue` 等模块在本仓库之外的历史分支上，当前树内引用它们的脚本无法导入。
