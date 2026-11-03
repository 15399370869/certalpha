# 外部行情采集、交叉核验与版本绑定重放

## 用途和准入边界

外部行情先进入独立暂存包，用于发现解析、单位、覆盖和跨服务数值差异。此模块不接管 CSMAR 原始层，不接入正式组合执行器或既有模拟交易账户。三个结论单独输出：

1. 同一次响应能否被另一套位置解析器正确读取：`same_source_parser_checks`。
2. 固定股票、日期、字段和复权口径下，不同上游服务的数值是否在容差内：`cross_validation`、`numeric_summary`、`numeric_differences`。
3. 冻结输入、协议和解析代码能否离线重放：`REPLAY_MATCH`。

三项均不等于历史版本真实性、完整 PIT 或正式交易源验收。`complete_PIT` 固定为 `NOT_CERTIFIED`，`production_use_allowed` 固定为 `false`；当前没有“点击放行正式交易”的入口。

## 实现入口

| 文件 | 作用 |
|---|---|
| `scripts/collect_external_market.py` | 按显式代码名单和日期采集新浪、腾讯快照与 Baostock 日线；保留原始响应、SDK 返回、参数和时间；不自动重试 |
| `scripts/stage_external_market.py` | 从采集规格新建版本包；已有目录拒绝覆盖 |
| `certalpha/external_market.py` | 字段契约、单位转换、同源独立重解析、覆盖矩阵、状态/公司行动缺口、实际文件哈希验证 |
| `certalpha/data_cross_validation.py` | 复用既有不同上游判定与容差规则；冲突隔离，不多数投票、不自动替换 |
| `scripts/replay_external_market.py` | 先核对字节哈希，再在独立进程中执行随包冻结代码，核对原报告及导出件 |
| `profiles/pku_certalpha/external_market_sample_plan_v1.json` | 五只股票、九个交易日的示例范围；为回顾性数据质量检查，不声称策略事前预注册 |

## 数据契约

完整机器契约存于每个版本的 `protocol.json/data_contract`，不能只依赖本说明。

| 项目 | 规定 |
|---|---|
| 主键 | 来源 × 带交易所的股票代码 × 日期 × 字段 × 复权 × 查询时点；重复拒绝 |
| OHLC | 元/股；非正数和非有限值保留为缺失；检查最高最低价关系 |
| 成交量 | 股；不能把手与股混用 |
| 成交额 | 人民币元；名称带“万”不能据此重复乘 10,000 |
| 更新频率 | 日线或显式日期的收盘后快照；当日快照不计作历史日线覆盖 |
| 可得时间 | 当前查询不得早于采集结束；不得将查询到的历史行回填成过去已知 |
| 复权 | `raw` 或 `qfq_current` 明确声明；不同复权价格不直接比较；当前前复权不证明历史复权版本 |
| 缺失 | 不补零，不将无报价推断为停牌，不将未知 ST/退市/限价状态补 False |
| 来源独立性 | DSA 腾讯与 easyquotation 腾讯均为 TENCENT；两个包装器不算两个上游 |
| 历史状态 | 须提供有时间和来源位置的显式事实；当前查询和历史可得资格分别计数 |
| 公司行动 | 分红查询不覆盖全部股本变动和退市结算；现金金额、股权比例、到账时点不能凭空补齐 |
| 当日使用 | 仅验证；收盘后查询不假设其在当日决策时点已可用 |
| 血缘 | 原始响应（如有）→ SDK 返回 → 冻结适配器 → 规范化值 → 覆盖与比较报告；各输入实际 SHA256 绑定 |

沿用原交叉检查协议的绝对容差：价格 0.005 元/股、量 99 股、额 1 元，另有极小相对容差。容差没有按本次结果放宽；容差内一致不意味着逐位相同。TENCENT 与 BAOSTOCK 是不同交付服务，仍不能仅由服务名称推断其所有底层数据供应关系均独立。

## 解析规则与同源校验

easyquotation 0.7.7 新浪的 `close` 是昨收，当前价用 `now`；`turnover` 是股数，`volume` 是成交额。腾讯 SDK 的 `成交额(万)` 已换算为元；适配器优先读取逐笔汇总串中的更精确成交额。该 SDK 对 sh688/sh689 成交量存在 ×100 的单位问题，本模块仅对明确锁定的 0.7.7 做反向修正；未知版本直接拒绝。

同源校验独立按响应的逗号/波浪号字段位置重解析，与同一次 SDK 返回比对，涵盖键是否齐全、OHLCVA 数值及缺失模式。它没有重新联网查询来充当同源真值。仅存 SDK 返回、未保存协议响应的日线捕获显示 `NOT_AVAILABLE`，不得当作同源解析通过。

## 本次真实数据结果（2026-10-30）

结果目录：`certalpha_runs/external_market_20261030/`。最终使用 `*_v3`；早期版本保留，不能挑选其较好读数代替最终结果。

| 范围 | 结果 | 边界 |
|---|---|---|
| `full_market_staging_v3`：交易所名单 5,577 只，当日快照，两源 | 两源各 5,577 条返回；每源 5,571 条 OHLCVA 完整；同源每源 33,462 单元通过 | 仅一个收盘日；6 只部分 OHLC 为零，视为缺失 |
| 同批不同服务比较 | 33,432 组当前值一致；10 组冲突隔离；2 组缺少第二个有效值 | 10 组是 5 只北交所股票各自的成交量、成交额；未裁定哪源正确 |
| `history_v3`：5 只 × 9 日 × 2 源 | 90 个应有来源股票日槽位，36 个 OHLCVA 完整；36 个共同股票日 OHLC 差 0，成交量最大差 47 股 | 腾讯返回 37 行且成交额全缺；Baostock 无北交所覆盖；不是全市场历史验收 |
| `live_staging_v3`：新采 5 只、9 日 | 55 个应有来源股票日槽位，46 个完整；两快照源各 5 条，Baostock 36 条 | Baostock 北交所 9 个槽位缺失 |
| 状态与公司行动 | 36 行状态原件，72 个 ST/停牌事实；7 条带登记/除权日的部分现金分红事实，保留原供应商字段 | 450 个应有状态单元中历史 PIT 合格为 0；分红到账时刻、股权比例及全类型事件覆盖仍缺 |

五股票范围为贵州茅台、平安银行、宁德时代、晶晨股份、安徽凤凰（600519.SH、000001.SZ、300750.SZ、688001.SH、920000.BJ）；历史日期为 2026-10-20 至 2026-10-30 的九个交易日。这是固定演示样本，不外推全市场历史覆盖。

旧 `snapshot_market_v1` 揭示原探测器并发命名的保存缺口：新浪原件缺 777 个键、腾讯缺 660 个键，同源审计失败。新采集器按源串行、按批次唯一文件名保存，`full_market_staging_v3` 重新捕获并通过。旧包保留失败记录。

## 使用方式（Windows CMD）

先进入工程，采集与分期目录必须使用新名字，不能覆盖冻结包。示例日期是本次实际检查范围；将来需先修改计划中的日期、预期交易日和股票范围，不能把旧模板当作最新数据请求。

```bat
cd /d "D:\Quantity Finance\ai挖掘因子\certalpha"
.venv\Scripts\python.exe scripts\collect_external_market.py --plan profiles\pku_certalpha\external_market_sample_plan_v1.json --out certalpha_runs\external_market_capture_new --deps "C:\Users\17479\Documents\Codex\2026-10-09\d3-freeze\upstream_probe_20261030\deps"
.venv\Scripts\python.exe scripts\stage_external_market.py --spec certalpha_runs\external_market_capture_new\capture_spec.json --out certalpha_runs\external_market_staging_new
```

采集依赖在独立目录，easyquotation==0.7.7、baostock==0.9.4；不改变主工程依赖锁。`--deps` 可指向同版本的独立安装目录。缺依赖或源不可达会在 `collection_log.json` 登记，不偷偷换源。`capture_spec.json` 的 `plan`、`captures` 和 `evidence` 也可用于导入已合法取得的数据。

查看 `coverage.csv`，每行是来源×股票×日期，六个字段各自有 True/False；`state_and_corporate_gaps.json` 列缺口，`expected_report.json` 包含全部比较与具体冲突值。

```bat
.venv\Scripts\python.exe scripts\replay_external_market.py --bundle certalpha_runs\external_market_20261030\full_market_staging_v3 --expected-binding b0049ce9ff3f43b48f2a777db889df19ab2d0e08a2368707c87da9425ab4dc20
```

请将绑定摘要另外保存。包内自带哈希能发现单项损坏或错配，不能独自抵御“整包与全部收据一起被替换”；外部保留的摘要用于检测整包替换。这不是数字签名或第三方可信时间戳。

## 冻结与离线重放边界

`bindings.json` 逐文件绑定输入、元数据、协议、执行适配器代码和运行时版本。代码和数据聚合摘要必须从实际清单重算，伪造 64 位字符串会被拒绝。`release.json` 再绑定期望报告和导出件；重放重新计算整个报告并精确比较。

子进程使用 `-I -B`，只导入随包代码，拒绝额外模块和字节码文件。Python 审计钩子拒绝网络、子进程、写入以及包目录和 Python 运行时以外的文件读取；测试包含这些拒绝路径。此防护针对受信任 Python 重放管道，不是面向恶意本地二进制的 OS 沙箱。Python/pandas 版本必须相同，运行时安装本身仍是信任边界。

三份最终包均为 `STAGED_BLOCKED`：可以证明检查工具运行且版本可复算，尚不能宣称“全市场历史日线、完整 PIT、正式交易输入已验收”。下一步应补带来源时间和历史版本的状态档、完整公司行动覆盖、封闭成交条件和未决跨源差异裁定，而非降低门槛。

## 检查与工程集成

```bat
.venv\Scripts\python.exe -m pytest tests\external_market\test_external_market.py tests\test_data_cross_validation.py -q
```

本次专项与原交叉验证合计 37 项通过。新增测试放在独立子目录，未擅自更新既有封存测试清单；不声称全仓回归重新认证。纳入全仓认证时须用项目完整回归成功后刷新 inventory 的既有流程。新增包代码会影响依赖全包指纹的旧模拟交易账户：旧账户不得回填新指纹，需要按新版本建立新合同/账户。
