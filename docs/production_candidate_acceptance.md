# 本机生产候选／影子链验收（2026-10-31）

总体状态：LOCAL_SHADOW_REHEARSAL_ONLY。七项条件尚未全部关闭，production_use_allowed=false。

## 实际入口

账号 production_candidate_local 已写入 profiles/pku_certalpha/online_shadow_web_v1.json；保留原账号和配置备份。

调用链：workspace_server.Handler → online_shadow_web.enqueue → scripts/online_shadow_daily.py → CandidateRuntime.tick → ShadowService.daily / stock_predict → 目标权重与不可成交的订单意图。

数据：登记 CSMAR 开发面板。固定股票名单由前 200 日完整价格记录按原列顺序选出前 10 只，并在合同中固定。训练截止 2018-10-30，决策日 2018-10-31。此名单为明确的研究范围，不能宣称指数 PIT 成分池或独立股票样本。

模型：固定 alpha=1 的三特征 Ridge（mom5/mom20/vol20），不是 448 特征 D2 教师。无选参路径；D2 自适应模型、原始数据清洗与成交持仓尚不在无前视验收范围。

执行协议：shadow_top5_equal_intents_v1，按得分与股票代码排序、Top5 等权。只记录目标和 next-session 订单意图，不更新已成交持仓、不模拟现金、不输出可交易收益。由于交易状态、公司行动和真实交易日历未通过本版本验收，订单意图永久标为 BLOCKED_PENDING_EXECUTION_INPUTS；改变该条件需新协议和验收，不能手工改状态放行。

## 证据位置

- 最终故障演练：certalpha_runs/production_candidate_20261031/rehearsal_v4/report.json（16 项全部通过）。
- 本机已登记实例：certalpha_runs/production_candidate_20261031/local_shadow_v2/。
- 发布回执：该目录 deployment_receipt.json，包含网页任务控制器启动的 worker 回执；实际 HTTP 验收作为另一个独立文件交付，不回写旧回执的未测试字段。
- SQLite 备份：deployment_backup.sqlite3；恢复需使用新的路径，然后比对 audit head、facts 和决策，不能覆盖正在使用的数据库。
- 旧版和首轮失败：rehearsal_v1/v2/v3 与 local_shadow 保留。v1 的子进程默认编码错误已修复，后续又增加租约代次隔离；以 v4 和 local_shadow_v2 为当前验收版本。

## 日常运行

在项目根、项目 Python 3.12 环境运行：

```powershell
.\.venv\Scripts\python.exe scripts/online_shadow_daily.py --job certalpha_runs/production_candidate_20261031/local_shadow_v2/job.json
.\.venv\Scripts\python.exe scripts/production_candidate_control.py --db certalpha_runs/production_candidate_20261031/local_shadow_v2/account.sqlite3 --action health
.\.venv\Scripts\python.exe scripts/production_candidate_control.py --db certalpha_runs/production_candidate_20261031/local_shadow_v2/account.sqlite3 --action monitor
```

此实例的 job 固定在历史决策日，不会伪装为今日更新。登记新日输入必须提供内容哈希、历史前缀哈希、可用时间和质量状态。历史修订、不同内容重复请求、未通过的跨源状态都会拒绝。FORWARD_SHADOW 同时检查当前日期与时效，且仍拒绝未验收的状态和公司行动覆盖。

任务状态持久化在 SQLite runtime_jobs。相同版本／日期对应同一任务键；重复完成请求返回原记录，冲突内容拒绝。运行任务有超时租约；进程崩溃后等待租约过期再恢复。递增 attempts 作为代次栅栏，旧 worker 不能提交，也不能将新 worker 标为失败。运行结果与 runtime_decision 原子提交，预测事实允许幂等重放。此链不含真实成交或确证机会消耗，因此不能外推为这些外部系统已经验收。

monitor 是可调用的本机检查入口，本版本未安装系统定时服务、未配置外部通知，不能宣称已具备无人值守监控。失败、空预测、时效、输入哈希、来源状态、任务租约会写入持久化本机告警并阻止受影响决策。漂移阈值、资源配额和断电通知仍待验收。

## 发布、恢复与权限

运行器仅有推理应用角色；发布、回滚和备份要求 release_operator，并记不可修改审计。命令行的应用角色不是安全边界：同一 OS 用户仍可能直接访问文件。尚未配置独立 OS 账号、ACL、服务身份，不能把本机应用角色测试解释为业务权限隔离通过。

升级先在新目录部署，核验已通过报告的源码哈希，再切换 server allowlist。deploy_local_candidate.py 会备份旧 allowlist，失败时恢复；release_operator 可通过 control CLI 的 rollback 动作切回已登记 release。已有模型和合同不可改写。数据库 v1 建表、DDL 事务失败回滚和 SQLite 备份恢复已演练，但依赖安装、干净主机启动、多版本迁移兼容尚未完成。

## 七项判定

| 条件 | 当前判定 | 仍需关闭 |
|---|---|---|
| 数据持续更新 | 部分完成 | 真正新日期输入、完整字段与公司行动、跨源异常修复后再入库 |
| 活动模型无前视 | 部分完成 | 原始清洗、D2 选参／权重、真实持仓订单及其他数据读取路径 |
| 运行与恢复 | 本机影子范围通过 | 外部成交与确证系统需各自幂等联验 |
| 发布升级回滚 | 部分完成 | 干净环境部署、依赖离线包、真实跨版本迁移演练 |
| 监控处置 | 部分完成 | 系统定时运行、外部通知、模型漂移和资源配额验收 |
| 权限隔离 | 部分完成 | 实际独立 OS 账号、ACL、后台身份及凭据访问验证 |
| 效果证据 | 未通过／待证据 | 独立区间筛选增益与同成本、同约束的可成交组合效果 |

16 项工程演练和 20 项既有回归并不证明经济有效性、独立收益或七项全部关闭。失败版本、阻塞原因和未验收项必须随发布清单保留。
