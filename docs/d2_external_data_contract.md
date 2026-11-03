# D2 外部数据合同与发布门禁 v1

本次实施对应 P0-1。用户在讨论官方 CSMAR 增量或外部数据重训两条路径后，明确允许从 AKShare、同花顺、Qlib 等外部渠道取数，并要求继续完成任务。本实现采用独立外部合同与新模型版本，不把外部价格拼接进旧 CSMAR 模型。保留旧模型、旧数据和原日更阻塞记录。

## Explore 与 Plan 记录

已核实：CSMAR 训练合同使用 `Adjprcwd / Clsprc` 调整 OHLC，成交量与成交额保持原单位；旧日更路径没有外部数据等价性证明。外部源的复权算法及成交量调整行为存在差异。现有训练矩阵是 240 股票上下文、455 特征、3 股票子池 × 2 随机种子 × 3 折。代码仓库有大量其他任务改动，采用隔离副本实施，仅交付明确列出的新增文件。

计划 v1 的目标是共享输入校验、隔离新训练版本、完整门禁后发布影子预测。验收需要真实新日期数据通过检查并生成预测回执；代码测试通过不代表 P0-1 已完成。用户许可外部来源是本次外部路径的实施依据，不是数据质量或投资有效性的豁免。

## 数据语义

- 当前适配器为 Baostock。AKShare 是接入库，需要继续标明实际提供方；Qlib 是研究与数据处理框架，不被当成一个独立、已获准的数据源。同花顺可扩展为另一版本合同，不能逐字段替换此版本。
- OHLC：不复权日线乘对应日期已生效的 `backAdjustFactor`。事件发生前使用初始基数 1；复权事件状态可以向后延续，行情缺口不能填充。
- 成交量：原始股数；成交额：原始人民币金额。不得将后复权接口调整后的成交量混入原始成交量合同。
- 每日资格：上市日期不晚于当日、当日早于退市日期、股票类型明确、日线 `tradestatus=1`。此版包含 ST；`isST` 仍要求已知。停牌需明确的 `tradestatus=0`。缺行情、状态未知不能推断为停牌或不合格。
- 固定保留完整 240 股票上下文；退市或停牌使用明确原因排除当日资格，不能从上下文移除股票。日历逐自然日验证，长请求分年归档，防止上游截断为 2,000 行而误认为完整。
- 当前查询的历史记录标记为历史重建，不声称恢复了当年发布时的 PIT 数据。仅开发研究及影子预测可用，投资准入、正式确证和交易权限均为 false。

## Implement

新增文件：

- `certalpha/d2_external_contract.py`：合同、代码版本绑定、原始响应验证、严格市场输入校验、统一特征构建。
- `scripts/collect_d2_external.py`：固定股票清单采集、逐年日历、单股票独立进程超时、失败归档、可恢复采集。同一时刻只使用一个网络工作进程，避免匿名会话的登录/退出互相干扰。
- `scripts/run_d2_external.py`：freeze / preflight / prepare / train / predict 五个命令；训练前先检查训练窗和计划推理窗。
- `tests/test_d2_external_contract.py`：非法输入、未知资格、错误复权、文件篡改、标签边界、旧模型拒绝、整日发布与重复运行。

原始行情缺口先拒绝；特征公式中的零方差等数学缺失按原有、同时用于训练与预测的标准化约定处理，二者不混淆。训练仍限于原 2019—2020 开发日期，5 日标签不得越过冻结开发边界。近期标签不进入拟合、奖励或挑选模型。

冻结新合同后，任何绑定代码改变都需新合同/模型版本。外部特征合同包含数据合同摘要，旧 CSMAR 模型不能通过核对。18 个预定模型全部完成才产生模型注册表；不存在历史最优模型自动上位。每日发布重新校验数据、模型和注册表，只落一个完整日期文件。重复结果幂等，不同结果不得覆盖已有日期。

每日数据还会重新验证训练期六字段及资格指纹。上游回溯修订导致指纹变化时，必须建立新的训练版本，不能继续使用旧权重。

## 使用顺序

在项目根目录，使用项目 Python 环境。以下路径参数须指向本次版本的工件目录；`--out` 除日更输出及采集恢复外必须是新目录。

```powershell
.venv\Scripts\python.exe scripts\collect_d2_external.py --legacy-inputs <旧inputs_v1> --deps <现有baostock依赖目录> --out <capture> --end <已收盘日期>
.venv\Scripts\python.exe scripts\run_d2_external.py freeze --legacy-inputs <旧inputs_v1> --out <contract目录>
.venv\Scripts\python.exe scripts\run_d2_external.py preflight --contract <contract目录\contract.json> --capture <capture> --day <日期> --out <preflight目录>
.venv\Scripts\python.exe scripts\run_d2_external.py prepare --contract <contract目录\contract.json> --capture <capture> --preflight <preflight目录> --out <新inputs目录>
.venv\Scripts\python.exe scripts\run_d2_external.py train --inputs <新inputs目录> --out <新matrix目录>
.venv\Scripts\python.exe scripts\run_d2_external.py predict --registry <新matrix目录\registry.json> --capture <capture> --day <日期> --out <影子预测目录>
```

失败退出码为 2，详细原因保存在 `<out>_errors` 中；预检将每类错误的股票和日期写入报告。采集可用 `--resume` 继续同一冻结请求，校验已成功响应后复用；失败响应保留在 parts 中。不得用部分采集、删股票、补行情或手工改 `training_allowed` 来解锁。

## 验证、提交和回退

运行新增测试及原有 D2 输入、CSMAR 合同、日更门禁和学习器测试。真实验收另存源响应、合同、预检、训练、模型注册表和每日输出，不用合成测试替代。交付报告明确区分工程测试、真实数据门禁、重训和发布状态。

此路径尚未替换原有每日定时任务。待真实验收完成后才能将新注册表接入调度。回退时停止调用新命令即可，旧数据和模型不受影响。提交仅包含本次新增文件；没有远程仓库时交付本地提交和 PR 草稿，不声称已创建远程 PR。
