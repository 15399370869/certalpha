# CertAlpha — AI 驱动的纪律化因子挖掘智能体

面向 A 股的因子挖掘与验证系统：LLM 生成可证伪的研究假设，受限 AST 把假设编译为表达式，前视、覆盖度、样本外表现、交易成本和多重检验闸门执行裁决，试验过程写入可追溯台账。

## 可信度工程

- [公式规范化与语义去重 v1](docs/semantic_dedup_v1.md)：用 AST、代数规则和冻结样本行为指纹识别重复候选。
- [负对照与安慰剂体系 v1](docs/negative_controls_v1.md)：验证无效、错位和泄漏信号是否会被流水线误放行。
- [正式因子稳健性矩阵 v1](docs/robustness_matrix_v1.md)：覆盖 14 个扰动维度，并展示最差折、失败比例和敏感区域。
- [统一候选对象与搜索奖励合同 v1](docs/unified_candidate_search_v1.md)：多种搜索器共享候选身份、试验预算和多目标奖励。
- [LangGraph 小型多智能体试点 v1](docs/langgraph_pilot_v1.md)：三个受限专业角色配合固定程序门禁，支持预算、暂停、重启恢复、人工边界和表达式/输出/预测行为三层多样性追踪。
- [股票—日期层与候选因子层双层隔离 v1](docs/dual_isolation_v1.md)：Ridge v2 的八项执行证据已独立核验为 `MODEL_ISOLATION_VALIDATED`，28 个 CPCV 划分均在各自训练组内选参；这只证明登记的 Ridge 基线和候选试验遵守隔离协议，候选效果为负、总体 `effectiveness_status=NOT_ESTABLISHED`，不得作为收益或模型优越性证据。

## 数据边界

项目的正式 A 股数据源为 **CSMAR**。用户提供的 CSMAR 原始包位于工程的 `data_csmar/`，统一入口是 `certalpha.csmar_loader` 和 `certalpha.pit_data.get_panel(...)`。

- 显式选择 `data_source=csmar` 时，数据缺失会直接报错，不会自动降级为演示数据。
- PKU 多因子链只读取 `data/pku_csmar/`，入口为 `certalpha.pku_data`。
- 原始包、准备数据和每次运行都由 SHA-256 清单绑定。
- 历史上误称为 Wind 的 CSMAR 数据已统一改名；`data_wind`、`wind_loader`、`CERTALPHA_WIND_*` 不再是活动接口。
- 旧 Task5 数据和运行模块已退役，不能作为 CSMAR 结果或产品效果证据。
- 当前结论只认 `profiles/pku_certalpha/active_evidence_registry_v1.json`：只有
  `status=ACTIVE` 的记录可进入完成率、模型排行榜、首页成果、答辩数字和
  确证合同；`HISTORICAL`、`REVOKED`、`SUPERSEDED` 仅保留审计可见性。

PIT 契约与边界见 [docs/pit_data_layer.md](docs/pit_data_layer.md)，验证记录见 [docs/pit_data_validation_20261018.md](docs/pit_data_validation_20261018.md)。

## 快速开始（Windows / Python 3.12）

```cmd
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python scripts\workspace_server.py
```

浏览器打开 **http://127.0.0.1:8600**。

- AI 对话需要 BAI/OpenAI 兼容 Key：`python scripts\workspace_server.py --key sk-xxx`。
- 不带 Key 时可以演示离线候选，但演示候选不等于正式 CSMAR 研究结论。
- CSMAR 准备数据需要重建时运行：`.venv\Scripts\python scripts\build_pku_csmar_data.py --replace`。

## 验证

```cmd
.venv\Scripts\python tests\run_all.py
.venv\Scripts\python tests\test_pku_csmar_isolation.py
.venv\Scripts\python tests\test_csmar_loader.py
.venv\Scripts\python scripts\pit_data_selftest.py
```

`tests/run_all.py` 会在执行前核对测试文件、源码哈希、依赖锁和预期用例数。纯 pytest 文件也会被显式收集，零测试退出不能冒充通过。

## 主要目录

- `certalpha/`：因子合同、闸门、PIT 数据层、台账和研究编排。
- `certalpha/csmar_loader.py`：CSMAR 原始数据装载与来源锚。
- `certalpha/pku_*.py`：独立的 PKU 数据、候选、选择、模型核与确定性模块。
- `data_csmar/`：CSMAR 原始数据和全量文件清单。
- `data/pku_csmar/`：从 CSMAR 构建的 PKU 准备数据。
- `profiles/pku_certalpha/`：CSMAR-only 的冻结实验配置。
- `certalpha/active_evidence.py`：活动证据注册表校验、成果出口过滤及确证引用门禁。
- `legacy_revoked/`：明确撤销的旧结果、旧测试和误命名适配器；其中材料不得进入当前结果引用。
- `tests/`：活动回归测试，文件和用例数以 `tests/test_inventory.json` 为准。

## 当前隔离状态（2026-10-23）

- CSMAR 原始层绑定 49 个上传压缩包和 408 个数据文件。
- CSMAR 原始数据锚：`9e3dc5109b24dc84d24098f5dcadb558650cf4b32597e6cdd93fe01b42490afd`。
- PKU 准备数据清单：`c4d819b5a32e2df695e9cedb387059bbde151a1e7732b7c42900cd396e1d3763`，包含 30 个独立定义的价量、风险和流动性特征。
- 旧 `task5_data`、`task5_data_dev_v6.zip`、`scripts/task5_*.py` 和 `certalpha/task5_*.py` 已删除。
- 旧 Task5 派生运行结果已移入撤销区；必须在 CSMAR 新链上重新运行，才能形成新的因子、D2 或 D3 结果。
- CSMAR Ridge v2 已形成双层隔离执行证据，但尚未形成新 D2 教师冻结或 D3 解释蒸馏，也未打开 sealed holdout。

## 诚实边界

系统证明的是“候选按指定协议执行后尚未被证伪”，不承诺发现 alpha。历史结果只有在数据源、股票池、日期区间、预处理、成本模型、代码版本和协议版本一致时才可比较。旧 Task5 结果已经撤销，不能用来支持当前 CSMAR 链的有效性。

## 外部行情暂存验收（2026-10-30）

新增[外部行情采集、同源解析核验、跨服务数值检查与冻结重放](docs/external_market_staging.md)。真实验收包在 `certalpha_runs/external_market_20261030/`，最终版本为 `history_v3`、`live_staging_v3` 和 `full_market_staging_v3`。来源状态、历史覆盖、公司行动缺口和具体数值差异随包保留；全部仍为 `STAGED_BLOCKED`，不得称为完整 PIT 或正式交易源验收通过。
