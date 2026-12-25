# 有预算的因子迭代

需要按诊断修改表达式、比较六组等预算实验时，请使用 [AutoResearch V2.1–V2.5](autoresearch_v2.md)。下文保留 V1 单窗口研究的复现方法。

本轮[只读报告](http://127.0.0.1:8600/factor-autoresearch-20261210.html)可以通过直达地址打开。重新运行实验使用下面的命令，会创建新的输出目录，保留此前的报告与台账。新运行不会自动发布到网页。

## 运行

在 CertAlpha 仓库根目录的 PowerShell 中执行。

```powershell
$run = "certalpha_runs/reversal_" + (Get-Date -Format 'yyyyMMdd_HHmmss')
.\.venv\Scripts\python scripts/run_bounded_factor_research.py --out $run
.\.venv\Scripts\python -c "import sys;from certalpha.bounded_research_verify import verify;print(verify(sys.argv[1]))" $run
```

本机需要既有 CSMAR 开发面板及清单。脚本先检查七个输入文件的 SHA-256，并冻结协议、源代码指纹、数据范围和预算。默认提案选择与当前保留窗口对数距离最近的未试窗口，无外部模型请求。

## 本地代理如何参与

使用同一个命令并加上 `--proposer stdio`。进程会在标准输出逐轮给出一行 JSON，列出父版本、剩余可试窗口和已结束的探索记录。代理向标准输入写入一行 JSON，示例如下。

```json
{"parent":5,"window":8,"hypothesis":"延长窗口可能减少短暂价格反弹的噪声。","falsifier":"若相对父版本的配对五日净改善不足5个基点，则不保留。"}
```

应读取每一轮请求中的父版本。校验器拒绝不存在的窗口、重复候选、错误的父版本和额外字段。代理不能更改打分代码、成本、截止日或预算。输入中断或协议错误会停止工作，保留已有事件。没有后台无限循环、自动重试或自动恢复。子候选评价异常会消耗本轮预算并保留父版本。该接口不负责调用供应商服务。

## 解释结果

每个目录包含冻结的 protocol.json、追加写入的 events.jsonl、逐轮 results.tsv、summary.json、verification.json 和可直接打开的 report.html。哈希链和校验器核对已记录事件的一致性，不是外部签名。预算为五个候选，另外计算起始基线。探索目标与相对初始基线、当前父版本的五日成本后净增量有关，同时要求有足够多的共同周期，且有方向的日 RankIC 不显著变差（本实验使用固定的 0.0025 容忍度，并非统计显著性检验）。完整阈值见 protocol.json。

2019–2020 搜索，先冻结，再使用 2021 做历史复核。历史复核段在此前研究中已经使用；该流程不声称有独立样本外证据。无法确认退出的周期不计入配对，研究结论受覆盖率与日线成交代理限制。保留只影响本次搜索的下一轮父版本，不修改正式因子池或模拟账户。
