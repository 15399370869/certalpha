# 试验台账核对与恢复

## 计数与关联

- 每条非 ICIR 事件计一次尝试。全局预算使用试验事件数与已保存预算计数的较大值，保留历史较高的计数。编号独立递增，分域 DSR 继续按协议、研究批次与清单过滤。
- 历史编号冲突保留原行，用编号和行号构成稳定引用。新记录有独立的 trial_key，观测必须带试验编号。相同观测重复提交不增加记录。不同观测、父记录不唯一、写锁超时或文件损坏会阻断写入。
- 旧观测未能按编号和已有因子、协议、批次、公式字段关联时，列入 unresolved_observations，排除出 ICIR 序列与公式历史。需对照原始运行证据人工核查，禁止按行距猜测归属。
- 同目录的 trial_events.*.jsonl.bak 只保留历史编号上界。复制台账时须一起保留，避免回收已清理编号。

## 隔离核对

在新建隔离目录中放入完整事件文件、计数文件和历史备份。下面以仓库下的 ledger-copy 为例。首条命令仅读取研究记录，文件锁可能生成 .lock 文件。第二条命令会更新指定目录的计数文件。

```powershell
.venv/Scripts/python.exe scripts/audit_trial_ledger.py --directory ./ledger-copy --details
.venv/Scripts/python.exe scripts/audit_trial_ledger.py --directory ./ledger-copy --reconcile
```

先核对 attempt_count、stored_count、next_trial_id 和冲突清单。重复对账后，计数文件与事件文件应保持逐字节一致。计数同步不能解决历史归属问题。若试验事件已同步而计数更新失败，先核对对应事件并恢复计数，避免重复提交试验。

## 只读追溯

在仓库根目录运行下面的命令核对工作台历史和中证 1000 结果。可重复传入 --evidence 指定其他历史报告、挖掘日志或预筛结果。输入仅限获准核查的历史输出，不读取封存数据。

```powershell
.venv/Scripts/python.exe scripts/audit_trial_ledger.py --directory ../.locks --trace --evidence certalpha_runs/workspace/history.jsonl --evidence certalpha_runs/zz1000_rerun/zz1000_rerun_results.jsonl
```

- --trace 与 --reconcile 互斥。追溯只提供候选，不修改归属、不重算指标。工作台「历史结果 → 全局试验台账 → 查看待核查观测」展示前 50 条记录，每条最多 8 个候选，完整结果见命令行。
- 候选入口须早于观测行且具有相同的因子标识、公式指纹和协议指纹。双方均已填写的批次、版本、种子和因子族必须一致。missing 标出任一方缺失的字段。occupied 表示已有观测绑定，不应覆盖。
- 结果证据核对因子或运行标识、ICIR 和双方已有的指纹。evidence.source 是 sources 数组从 0 开始的索引，line 是从 1 开始的记录行号。JSON 单个对象的记录号记为 1。相同结果可能属于多次运行，n_trials 不可用于补写试验编号。
- 单个候选仍需核实。历史输出没有明确试验编号时，保留隔离，不能用最近时间、相邻行号或已占用候选的排除法补写。

## 版本差异诊断

v3 构建清单按文件原始字节生成指纹，旧清单需在干净发布分支重新构建。启动进程只在内存中保存文件级指纹。访问版本详情时显示最多 25 个发生变化的相对路径及变动类型。旧进程只能提供其启动时已采集的信息。

```powershell
.venv/Scripts/python.exe scripts/verify_workspace_build.py --port 8600 --compare-assets
```

仅在工作台项目身份一致时对照本地 dist 逐个核验静态文件。assets_match 只表明受检文件与本地磁盘一致。发布仍须满足构建清单、启动版本、工作区状态和复核时一致性要求，任一缺失均返回非零退出码。

## 上线与回退

正式切换前停止全部旧写入进程，备份整套台账和待确认队列，记录文件指纹。统一切换工作台和挖掘进程。新写入将自动更新计数检查点。仅当明确获准修复正式计数时才对正式目录执行 --reconcile。恢复时保留新增事件，禁止使用旧分配器续写。未产生新事件时可用备份回退计数。

[工作台版本验收](research_integrity_20261212.md)需要在干净的发布分支上执行 --build。单独 --stamp 无效。执行 --port 时，服务需返回同一项目及启动版本，当前文件与启动时一致，逐个静态资源字节相符。开发目录的隔离构建仅用于界面测试。
