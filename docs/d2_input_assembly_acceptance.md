# D2 采集、输入组装与训练—推理一致性验收

本轮范围是本机生产候选／影子环境。历史同口径链路通过工程验收；新采行情保留为 `STAGED_BLOCKED`，没有发布线上权重、替换股票池或授权交易。本文不构成独立收益或真实 ΔU 证据。

## 实现

- `scripts/collect_d2_model_history.py` 从冻结输入包与模型文件生成名单。18 个模型各 100 股，合并 192 股；嵌套截面因子和市场状态依赖原始 240 股上下文，因此采集全部 240 股。保留原始 HTTP 响应、逐股回执、失败原因、日期缺口、未复权 OHLC、成交量额和单独的复权因子。支持按哈希验证的断点续采。
- `certalpha/d2_input_assembly.py` 复用训练所用公共因子解释器、挖掘表达式编译器和模型排序方法，严格保持 448 个公共因子加 7 个挖掘因子的顺序。历史需求按表达式嵌套窗口计算，本版本最长 250 日，另留 20 日缓冲。行情缺口不做填价或填零；模型内部缺失值处理仍遵循原训练方法。
- 状态计算保留 240 股上下文。模型输入再按各自 100 股排序。公共因子的原全市场排名压缩到上下文排名之后，在本次全部开发样本上，模型最终排名与冻结输入逐元素相等；这项证据只覆盖本次绑定的特征契约和数据。
- `scripts/d2_factor_shadow_daily.py` 已调用共享输入转换函数。`predict_calendar_day` 用模型原始 `outer_start` 与完整交易日历定位当前策略区间，避免每日调用或滑动输入窗口重置策略。
- `scripts/assemble_d2_captured_inputs.py` 输出完整 455 维诊断结构、源间核对、逐模型覆盖记录和明确的禁止发布状态。带日期的校准水平不会用于声称更早的决策日输入；整个采集版本仍属于当前时点回抓，不能据此声称历史时点可得。

## 已运行验收

证据根目录：`certalpha_runs/d2_input_acceptance_20261031/`。

| 验收 | 结果 | 证据 |
|---|---|---|
| 注册 CSMAR 原始面板重新计算 | 240 股 × 441 日 × 455 特征；资格掩码、市场状态和各模型最终特征排名与训练包完全一致 | `training_inference_parity.json` |
| 冻结模型输出 | 18/18 模型，六种预测输出与保存结果逐元素一致 | 同上 |
| 真实重新训练 | 预先选定的 `p101_s17_f0`，使用重组输入重新拟合，与冻结权重及策略完全一致 | 同上 |
| 原始数据未来扰动 | 截断点后的价格被扰动，全部 455 个特征和状态在前缀内不变 | 同上 |
| 每日调用及策略切换边界 | 原全前缀调用每模型 4 个检查点；日历续算每模型 3 个检查点，18/18 通过 | `training_inference_parity.json`、`calendar_continuation.json` |
| 自动化测试 | 12 项通过，包含名单／契约拒绝、未来扰动、缺失值、嵌套历史需求、禁止装载暂存包、策略区间延续及既有 D2 训练测试 | `tests_final.xml` |

## 新行情证据与未关闭事项

本次请求 2024-01-01 至 2026-10-30，源交易日历包含 683 个交易日。240 股中 231 股取得区间内数据，共 154,830 条；目标日有 226 股有报价，14 股缺失。所有股票仍保留在原名单中。当前每个 100 股模型实际目标日报价覆盖分别为 93、95 或 96 股。

与本地 2026 年 CSMAR 数据交叉比对 38,139 条同股同日记录，原始 OHLC 和成交量完全一致；成交金额最大绝对差 0.5 元，在预设 1 元容差内。逐股对齐初始复权水平后，226 股中 96 股的复权序列曾出现超过 1 个基点的相对偏离，最大约 0.5715%。因此新浪后复权与 CSMAR 总收益复权不能被直接宣布等价。核对详情在 `assembled_v3/source_overlap.json`。

`assembled_v3` 含完整的特征名称、顺序和维度，但不承诺每个股日都有 455 个有限数值。目标日 203 股的 455 项均为有限值，各模型为 88 股；其余缺失可能来自行情窗口缺口或公式本身的未定义值，不能凭有限值计数推断可交易资格。详见 `feature_coverage.json`。

继续正式准入还需：对缺失股票提供可核实的停牌／退出等状态，建立 240 股逐日资格证明，并取得与训练一致的复权数据或以新的统一源协议重新训练、登记新版本。这些条件不能用缩小名单、现值回填或降低预筛阈值替代。

## 可复现命令

在仓库根目录、使用仓库虚拟环境执行。输出目录必须是新的版本目录；续采只对已绑定计划使用 `--resume`。

```powershell
.\.venv\Scripts\python.exe scripts/collect_d2_model_history.py --inputs certalpha_runs/d2_factor_learning_20261030/inputs_v1 --models certalpha_runs/d2_factor_learning_20261030/matrix_v1 --out certalpha_runs/d2_input_acceptance_next/capture --start 2024-01-01 --end 2026-10-30
.\.venv\Scripts\python.exe scripts/assemble_d2_captured_inputs.py --inputs certalpha_runs/d2_factor_learning_20261030/inputs_v1 --capture certalpha_runs/d2_input_acceptance_next/capture --out certalpha_runs/d2_input_acceptance_next/assembled
.\.venv\Scripts\python.exe scripts/accept_d2_input_assembly.py
.\.venv\Scripts\python.exe scripts/accept_d2_calendar_continuation.py
.\.venv\Scripts\python.exe -m pytest tests/test_d2_input_assembly.py tests/online_shadow/test_d2_factor_learning.py -q --basetemp=certalpha_runs/d2_input_acceptance_next/pytest_tmp
```

历史验收脚本绑定本轮的已登记开发数据与冻结模型，输出到本轮验收目录；它们不读取封存评估区间。`assembled_v1` 和 `assembled_v2` 是保留的中间诊断版本，应以 `assembled_v3` 为本轮最新组装记录。正式状态仍为 `production_use_allowed=false`、`trading_authorized=false`、`formal_delta_u=null`。
