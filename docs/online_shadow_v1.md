# D2 每日影子推理与候选学习 v1

## 当前交付

前提：AKShare 可以获得每日行情。这个前提只替代连通性工作，不授予完整 PIT、公司行动或正式交易输入资格。新增模块 `certalpha/online_shadow.py`、CLI `scripts/online_shadow.py` 和单次调度 worker `scripts/online_shadow_daily.py`。数据库与原纸面交易账户、旧 D2、tsfresh 一次性前向合同分开。

目前后端影子服务已接入 8600 工作台的「D2 影子模型」页面，可查看版本、预测、候选状态和任务收据，并触发已登记的每日 worker。尚未接入组合订单入口，也没有开启系统定时任务。真实工程冒烟使用已参与开发的 CSMAR 行情；不冒充 AKShare 实测或新的样本外效果。

## 两类模型

股票层采用固定 Ridge 基线：输入过去 5/20 会话收益和 20 会话波动率，预测未来 5 会话收益。所有输入先截断至训练截止日；标签仅保留在截止日前已经成熟的行，标准化只拟合这些训练行。固定 alpha=1，不在外层挑选超参数。模型权重、预处理、证券列、数据摘要、代码及运行时绑定后每日推理。

候选层采用 LogisticRegression 基线：输入仅为提案时可得的 AST 节点数、调用数、常量数、父代数。相似簇由项目既有规范化函数计算，不接受自填簇；父代必须已登记。基线尚未接入经济证据强度、探索区质量或概率校准，不能称为经济理解模型。

候选登记后等待未来 20 个连续登记交易会话。标签由冻结的平均 RankIC、最差五日块 RankIC、换手阈值共同确定。逐日值不可缺失，评价文件实际字节 SHA 与载荷必须一致。工程失败保留在预算账本，但其金融标签为 null，不能伪造成负收益或标签 0。调用者仍须提供可信评价程序的输出；文件绑定本身不证明指标计算正确。

学习最低启动条件是 100 个已成熟且去同簇的候选、至少两个标签类别。这是本原型的工程下限，不是统计功效结论。当前真实样本不足时返回 `WAITING_MATURE_LABELS`。模型创建后，只能为创建时间之后提出、与训练相似簇及训练父代不重叠的新候选评分。

## 版本、对照和晋级

模型只追加新 ID，不修改权重。初始版本通过 `SHADOW_START` 进入观察；候选挑战版本必须经过预先冻结的等预算选择对照，才能申请 `PROMOTE`。每批比较模型、固定种子随机和低复杂度启发式，候选池及评价日期相同；不是现有完整 AlphaScore 的对照，也没有证明经济净收益。

v1 保守示例规则：固定 20 个时间不重叠批次、每批 20 会话，候选不可复用；每批同预算，工程失败消耗槽位但不补金融序列；全部批次完成后，用批次成功率差做 9,999 次固定种子 bootstrap，模型相对两个基线的 95% 区间下界都大于零，才允许显式审核晋级。禁止增加批次一直测试到通过。此规则需要很长真实观察时间，并非统计最优设计；如需更短方案，应事先建立新合同和经过功效分析的评价设计，不能看完结果改规则。

`ROLLBACK` 只能选择已发布过的版本。所有 release 都只是影子用途，不授予正式交易资格。股票预测模型目前没有独立的自动冠军晋级统计，不能套用候选通过率的证据。

## 输入、运行与恢复

行情输入是列为冻结股票、行为递增交易日期的 close parquet。需要保留从训练起点到决策日的完整前缀，保持同一复权口径。历史训练数据及已保存日度输入变更会拒绝，代码或运行时变化也需新版本。交易日历若用于生成经济标签，合同必须绑定日历文件、实际 SHA 和日期列表；仅有“已验证”字符串不够。示例 weekday 日历只准演示，不准生成经济标签。

SQLite 使用 WAL 和事务；事实、模型、预测及审计事件追加式保存，SQL 常规更新/删除被拒绝。CLI 每次操作先检验哈希链。它能发现普通损坏和不一致，不是管理员不可篡改数据库。备份使用 SQLite backup API，并打开恢复件重验链。

```cmd
cd /d "D:\Quantity Finance\ai挖掘因子\certalpha"
.venv\Scripts\python.exe scripts\online_shadow.py --db certalpha_runs\online_shadow_20261030\v3\shadow.sqlite3 --action status
```

其他命令均使用 `--input request.json`。动作包括 freeze、fit-stock、daily、propose、outcome、train-candidate、score、batch、compare、release、backup。CLI 源码的参数映射就是请求结构，验收目录含 model.json、contract.json、propose_example.json。

新建影子账本的可执行起点：

```cmd
.venv\Scripts\python.exe scripts\online_shadow.py --db certalpha_runs\online_shadow_live\shadow.sqlite3 --action freeze --input profiles\pku_certalpha\online_shadow_request_v1.json
```

该模板在真实日历未绑定前拒绝生成经济标签。若升级为 `VERIFIED_INPUT`，需在新的合同请求中加入 `calendar_file` 和 `calendar_sha256`，日历文件结构为 `{"source":"来源及版本","dates":["YYYY-MM-DD", ...]}`，保留实际原件。不得把旧合同的字符串直接改成已验证。

单次每日 worker 的 job.json 结构：

```json
{
  "db": "绝对路径/新影子账户.sqlite3",
  "contract_id": "冻结合同ID",
  "model_id": "冻结模型ID",
  "close_parquet": "绝对路径/已更新的收盘价面板.parquet",
  "available_at": "2026-10-30T18:00:00+08:00",
  "expected_session": "2026-10-30",
  "evidence_directory": "绝对路径/每日输入与收据"
}
```

```cmd
.venv\Scripts\python.exe scripts\online_shadow_daily.py --job job.json
```

退出码 0 为产生/核对预测，2 为等待行情，1 为失败。输入超出登记决策日、历史变化、代码漂移等会失败并留下唯一收据。worker 留存实际输入快照；没有自动下载、没有自动更改 job 的交易日期，也没有静默换源。可由外部调度器在数据更新后调用。

当日实际留存且模型在当日之前已冻结，才标 `FORWARD_SHADOW`；历史数据回补标 `HISTORICAL_CATCHUP`。前向影子标签仍不等于未暴露样本证明。

## 验收范围与剩余工作

专项测试在 `tests/online_shadow/`，独立于原封存 inventory。包含未来扰动、截断拟合、标签成熟、缺日期、伪造哈希、同簇与父代、SQL 不可变、重复推进、备份恢复、训练/评分/配对批次路径和不合格晋级拒绝。新增测试没有自动改写全仓认证清单。

真实验收目录 `certalpha_runs/online_shadow_20261030/v3/`：30 个既定证券列、180 个开发会话；截止第 160 个会话训练，随后逐日重放 20 会话。真实前向天数应为 0。人工构造的候选训练测试只证明程序路径，不证明候选学习效果。

最新补充验收在 `certalpha_runs/online_shadow_20261030/worker_acceptance/`：13 项专项测试通过；独立恢复数据库分别测试正常推进、重复执行、等待数据、未来可得时间拒绝。重复执行不增加预测条数，原 v3 数据库保持原验收状态。v1 是测试失败过程件，v2 是中间版本，均保留不覆盖。

## 8600 页面操作与接口

启动工作台后，进入左栏「D2 影子模型」，选择观察账户，查看冻结版本与代码匹配情况。点击「核对开发区回放样例」会运行真实 worker，保留输入快照、日志和任务收据；重复运行不增加预测条数。默认样例为 2018 年开发区历史数据，真实前向计数为零。

```cmd
cd /d "D:\Quantity Finance\ai挖掘因子\certalpha"
.venv\Scripts\python.exe scripts\workspace_server.py --port 8600
```

账户由服务端 `profiles/pku_certalpha/online_shadow_web_v1.json` 登记。默认演示数据库是 `certalpha_runs/online_shadow_web/development_demo/account.sqlite3`，从原验收数据库备份恢复，页面不会修改原 v3 或 worker_acceptance 验收账本。配置里的 db、job、receipt_dir 和 job 输入路径必须位于项目 certalpha_runs 内。登记新账户前须通过 CLI 初始化合同和模型，并更新其每日输入与 job。

GET `/api/workspace/online-shadow` 返回账户及模型；GET `/api/workspace/online-shadow/{id}` 返回预测、候选与收据；POST `/api/workspace/online-shadow/{id}/advance` 仅接受空 JSON 对象，沿用工作台同源检查。网页不能传入文件路径、替换模型或改评价门槛。同账户重复点击返回当前任务，全局只允许一个网页 worker。单次任务超时 180 秒；异常、等待数据及服务中断均显示独立状态。中断收据在读取时标记 INTERRUPTED，不把未确认结果当成完成，也不覆写原收据。

本轮前后端验收：20 项专项测试通过（原 13 项及新增 7 项网页适配测试）；TypeScript 与 Vite 构建通过；真实浏览器点击产生 PREDICTED 收据；API 验证未知账户、任意参数和跨站请求均拒绝。测试中的合成数据仅检验程序行为。记录见 `certalpha_runs/online_shadow_web/acceptance/`。全仓其他模块未在此次重做认证。

仍须继续：组合层接线、真实交易日历和每日输入更新、受控运行账号/告警与部署恢复演练、完整 AlphaScore 对照、候选行为相似度分组与概率校准、真实前向样本积累。每日原始价格可获取这个假设，无法替代这些验收。
