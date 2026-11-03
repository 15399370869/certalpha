# 第 7—9 项证据整改：2026-10-26

本次是工程补强和有范围的真实开发区验证，不是全链无前视或独立盈利验收。原始冻结模型、既有预测合同、历史 GA 统计缺口报告均保留。旧协议登记时间晚于训练完成的矛盾没有被本次登记洗白。

## 结论与关闭边界

| 项目 | 本轮实际交付 | 尚未关闭 |
|---|---|---|
| 7 全链前缀认证 | 比较所有返回阶段；严格模式要求预处理状态、选参、模型状态和订单；未来数值/缺失扰动；Python I/O 拒绝；隔离容器启动器；真实开发区 Ridge 原语探针 | 完整活动 GA 模型的原始行情提取、搜索/选参、股票池和订单适配器尚未统一重放；OS 隔离未实际运行；不得改为 CERTIFIED |
| 8 搜索统计输入 | 实际 GA 搜索入口接逐提案追加日志、父代、生成方式、种子/代数、版本、AST 簇、逐折逐日原始 IC、缺失槽位、选择决策；工程失败不伪造序列 | 旧 1,719 次提案无法事后恢复父代；新记录没有逐候选成交账本/净收益；内层选方向后不能直接计算独立检验 p 值 |
| 9 独立效果 | 防止探索重跑再发同名正式合同；单独登记未来组合规则；只读前向就绪检查 | 0 个可用会话，要求 131；组合 worker、准入与真实交易输入仍需验收；独立效果与盈利未建立 |

## 真实开发数据探针

`certalpha_runs/research_evidence_hardening_20261026/prefix_v2/report.json` 为最终版本。v1 是修复过程中生成的历史工程报告。

| 决策时点 | 成熟标签训练样本数 | 入选特征 | 截断 / 未来扰动 / 重复执行 |
|---|---:|---:|---|
| 2022-01-24 | 748 | 250 | 均通过 |
| 2022-08-23 | 957 | 250 | 均通过 |
| 2023-02-23 | 1,137 | 250 | 均通过 |

调用当前训练脚本共用的 `_fit_preprocessor`、`top_relevant`、`_freeze_ridge` 与转换函数，比较训练样本身份、处理结果、拟合参数、入选列、alpha、模型系数/截距和预测。先截断行情，再生成 t+5 标签并筛选已成熟样本。未来特征、未来价格及其缺失模式被扰动。各次重算禁止 Python 审计事件可见的文件访问、网络和子进程。

此处输入仍是既有 tsfresh 特征缓存；没有重提取全量原始行情，没有重跑完整 GA 或组合订单。因此报告固定保留 `end_to_end_no_lookahead_certified=false`。它不是原冻结 GA 模型完整认证，也不是收益验证。

## 文件访问隔离

`replay_io_guard.py` 是 Python 层防误读门禁。即便调用方吞掉 PermissionError，本次重放仍失败。原生扩展直接发起的系统调用不在它的保证范围内。

`isolated_replay_worker.py` 生成/执行 Docker 命令：镜像必须带 SHA256 digest；禁止网络；只读根文件系统；移除 capabilities；仅挂载逐文件哈希验证的当前变体 bundle 和一个全新输出目录。拒绝未登记文件、链接、输入输出嵌套及复用输出目录。不得把整个项目或完整数据根目录挂入截断 worker。

本机 Docker CLI 存在，但 `docker info` 报 Linux engine 命名管道不存在。未声称容器隔离已实测。当前启动器还需与完整活动模型重放适配器及固定依赖镜像接通；不能用启动器存在代替端到端运行证据。

## 新批次账本

生产入口 `scripts/run_tsfresh_stability_search.py` 在读训练输入前创建新运行日志；每次求值前先追加提案并 fsync。异常、拒绝和成功分别落档；进程中断保留 pending 提案。父代引用精确到 attempt ID，随机重启不虚构父代。`similarity_cluster=ast:...` 仅指精确 AST 簇，行为去重在后续选择事件体现，不能冒充完备语义聚类。

逐日 IC 保存 raw 方向和原日期槽位，不把缺失日期删成连续日历。实际内层方向仍由同批数据选择，日志明确禁止把定向后的序列当作独立确认样本。每条成功记录和工程失败均进入预算分母。Hash chain 防意外修改，不是管理员不可篡改存储。

真实开发数据小预算集成检查：`journal_v1/search_evidence.jsonl` 与 `journal_v1/report.json`。固定种子 20261026、population=4、generations=1，8 次提案，6 次评价，2 次工程拒绝，6 个已评价 AST，pending=0，逐日 IC 网格一致。候选不晋级、不替换既有模型。该检查证明接线有效，不证明搜索效果。

旧批次仍按原统计输入报告解释：1,719 / 672 / 1,047 / 646，范围仅该冻结 GA。无历史日度净收益与父代的部分保留缺失。FDR、DSR、PBO、Reality Check 均未被本次自动授权。

## 前向保护和独立组合计划

新探索搜索只输出 `prospective_forward_contract_proposal.json`，状态 `NOT_REGISTERED_EXPLORATORY_PROPOSAL`，生成独立 run ID。不能再自动生成现有正式合同文件或冒充原先注册的试验。

原预测合同保持不变，正式入口仍指向已有冻结执行副本。2026-10-26 的只读检查：`WAITING_MATURE_DATA`、available_sessions=0、required_sessions=131、scoring_performed=false、claim_created=false。

另行登记 `certalpha_runs/research_evidence_hardening_20261026/portfolio_forward_plan.json`。登记时在共享访问账本事务锁内检查原预测任务仍 REGISTERED、未绑定输入、未产生结果，再发布新文件。文件排他创建，不覆盖原合同；绑定实际代码/模型字节与完整组合协议快照。任何后续绑定变化会阻止验证，不能静默更新摘要。

组合计划从 **2026-10-27 起首个经核验合格交易日**开始另数 126 个信号日及 5 会话标签成熟期，使用同一冻结模型对、同股票池、同成本和成交规则；Top-10、5 日调仓、初始资金 100 万元、参与率 1%。预先登记条件为候选累计净收益 >0 且候选减基线累计净收益 >0。它只拟检验该固定情景窗口的实现净收益，不自动支持统计显著性或未来盈利保证。

该组合计划状态仍是 `REGISTERED_WAITING_EXECUTOR_CERTIFICATION_AND_MATURITY`；`verify_plan` 明确返回 BLOCKED、execution_authorized=false。需完成原始数据到订单前缀认证、冻结组合 worker/一次性访问绑定、合格交易输入以及数据成熟后才有执行资格。本次没有运行该窗口，也未把它并入已有预测结论。

## 回归与复跑

本次 7 个相关测试文件 57 个测试通过，记录于 `certalpha_runs/research_evidence_hardening_20261026/tests.xml`；不是全仓回归认证。最初默认临时目录因沙箱权限发生 setup 错误，改用任务工作区临时目录后完成测试。

开发区探针（输出必须不存在）：

```cmd
.venv\Scripts\python.exe scripts\audit_tsfresh_training_prefix.py --out certalpha_runs\research_evidence_hardening_20261026\prefix_new
.venv\Scripts\python.exe scripts\validate_tsfresh_search_journal.py --out certalpha_runs\research_evidence_hardening_20261026\journal_new
```

继续实施的准确顺序：先接通完整活动 GA 的阶段适配器和容器隔离；再为新候选批次接正式成交账本并按实际检验对象选择统计方法；最后满足冻结组合 worker 和日历条件后执行。以上任何一步缺失，都不能升级为“全链无前视”“独立因子有效”或“扣成本盈利”。
