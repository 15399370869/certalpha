# 三源核验推理 v1 与本机工程验收增补

2026-10-31，按用户授权，AKShare 与昨日接入工具参与新的数据准入版本。

## 当前实际入口

网页账号 `three_source_raw_inference` → `online_shadow_web.enqueue` → `online_shadow_daily.py` → `three_source_gate.validate_job` → `ShadowService.daily`。

固定范围为 000001、000002、000063、000100、000157、000166、000301、000333、000338、000408；来源于本次沪深300成分快照的代码排序前十只。该选择不声明历史指数成分。数据区间 2026-06-01 至 2026-10-30，共 103 个登记交易日。

AKShare/Sina 与 Baostock 对照历史 OHLC，最新交易日另用 easyquotation/Tencent 快照核验。data-source-api 与 Baostock 原生接口共享 Baostock 上游；腾讯的多个封装也只计一个上游。历史每天是两个上游，最新交易日是三个上游，不能宣称全历史三源覆盖。

在查看比对结果前，价格绝对容差固定为 0.011 元。4,120 个股票日 OHLC 字段通过；不采用多数投票，不平均冲突值，不填充缺失价格。成交量和成交额差异全部保留在报告中，这两个字段尚未获准进入本版模型。证券交易状态、公司行动和复权历史版本亦未在本版本获准作为成交输入。

## 准入与时点

正式登记的推理范围仅为原始收盘价三特征 Ridge 打分：mom5、mom20、vol20，alpha=1，标签跨度5个交易日。训练截止 2026-10-29，最后行情日 2026-10-30；预测实际生成于 2026-10-31。模型训练时先截断再生成成熟标签。本次回补不能证明过去决策时已拿到这些数据，也不是已成熟的前向收益结果。

新的 `source_admission` 在账本中不可覆盖，绑定股票池、日期、模型任务、规范化观测、行情文件、原始响应/供应商返回、日历和门禁代码。每次推理重新检查文件哈希、三源价格、面板与原始收盘价一致性、真实抓取时间、72小时上限和最新已完成交易日。来源过期、最新交易日不匹配、内容修订或冲突均报错；旧预测可以查看，不能借重放绕过新一次准入校验。

准入只对本版本有效。D2 的448特征模型、真实持仓及成交订单仍需各自的数据契约和验收。保持 `trading_authorized=false`、`independent_evaluation=false`，原有总体验收 `production_use_allowed=false` 不代表本版没有运行，而代表全项目尚未获得实盘/效果放行。

## 运行与更新

```powershell
.\.venv\Scripts\python.exe scripts/online_shadow_daily.py --job certalpha_runs/three_source_inference_v1/job.json
.\.venv\Scripts\python.exe scripts/candidate_watchdog.py --out certalpha_runs/engineering_local_v5/monitor
```

`three_source_inference_v1` 为冻结的本次输入版本，不能覆盖原件或改日期冒充下一次更新。新增交易日需重新采集并登记新输入/准入版本。当前没有安装每日行情自动采集服务。

Windows 任务 `CertAlpha-LocalCandidate-Watchdog` 每五分钟核对登记账号，当前用户登录时运行，最长两分钟，禁止并发实例，记录本地 `heartbeat.json` 和 `alerts.jsonl`。已同时覆盖原生产候选与三源账号。外部消息通知未配置，机器关机或用户退出时的持续可用性没有获证。

## 验收与剩余条件

- `certalpha_runs/three_source_inference_v1/`：冻结计划、11份采集返回、三源报告、来源准入、模型、实际网页任务回执、HTTP测试、数据库备份和专项测试 XML。
- `certalpha_runs/production_candidate_20261031/rehearsal_v6/`：原候选链16项故障演练；`local_shadow_v4` 为与最终每日入口对应的部署版本。
- `certalpha_runs/engineering_local_v5/`：跨链回归、独立执行会计检查、环境锁核对、任务计划XML、依赖安装失败与后续尝试、效果证据审计。此前失败保留。

七条件结论：数据准入在限定范围部分关闭；无前视仍限定已测试模型链；本机重复请求/中断恢复通过；干净依赖重建按实跑记录判定；本地定时监控已安装但外部通知和漂移仍缺；独立OS身份/ACL未具备；独立历史与前向效果未成立。不能将这些证据汇总成“七项全通过”。

正式 ΔU 仍为空。此前 baseline_discovery_20261025_v2 的结果带源码漂移失效标记；daily_sim_forward 和 fractional_simulation 的各自状态不能跨版本替代本次模型证据。本次获得的新行情不自动变为未参与开发的独立历史样本。

接口资料：[AKShare 官方股票行情文档](https://akshare.akfamily.xyz/data/stock/stock.html)。实际适配器、版本与原始返回绑定以采集回执为准。
