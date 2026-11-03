# CSMAR × AKShare × 聚宽数据交叉验证 v1

## 1. 定位

本层是数据审计层，不是新的生产数据源。生产研究继续只读取已登记的 CSMAR
面板；AKShare、聚宽和官方公告只能生成 `validation_only` 观察，不得覆盖、平均
或回填 CSMAR 数值。

冻结协议：`profiles/pku_certalpha/data_cross_validation_protocol_v1.json`。

核心实现：`certalpha/data_cross_validation.py`。

## 2. 独立性规则

- `JOINQUANT_GTA` 的上游仍是 CSMAR，不与 `CSMAR_LOCAL` 构成两个独立来源。
- AKShare 必须继续登记实际上游，例如新浪、东方财富、上交所或深交所。
- 来源数量不等于独立上游数量；准入按 `upstream_provider` 去重。
- 任一来源不一致都进入 `DISAGREEMENT_QUARANTINED`，禁止二比一投票或取平均。
- 交易所、指数公司或发行人原始公告可以作为权威锚，但仍必须保存原文快照和哈希。

## 3. 当前真实试跑

目录：`certalpha_runs/data_cross_validation_20261023/pilot_v1/`。

固定范围：600000、000001、000002，2026-09-07 至 2026-09-11，共 15 个
证券日；比较未复权 open/high/low/close、成交量和成交额，共 90 个比较组。

结果：

- CSMAR 当前本地快照与 AKShare 新浪接口的 90 个当前值比较全部在登记容差内；
- `current_cross_source_consistency=PASS`；
- `authenticated_historical_vintages=NOT_CERTIFIED`；
- 聚宽没有安装 SDK，也没有提供授权导出，因此明确登记为
  `NOT_RUN_REQUIRES_LICENSED_JQDATA_EXPORT`；
- 未修改生产 CSMAR 面板。

本试跑只能说明上述三只股票、五个交易日和六个字段的当前跨源一致性，不能外推到
全市场，也不能证明 2026-09 当时供应商返回的原始版本与今天重新查询完全相同。

## 4. 聚宽接入要求

聚宽应在其授权研究环境中导出原生 JQData 结果，并转换为统一 observation JSONL。
财务查询必须使用显式 `date=asof_date`；不得使用 `statDate` 结果冒充历史可得值。
指数成分使用带 `date` 的历史成分接口。每次导出必须保存：

- 完整 API 名与参数；
- 查询 as-of；
- 实际下载时间；
- 原始导出文件 SHA256；
- JQData SDK 版本；
- 适配代码 SHA256；
- 账号权限范围；
- 数据是否为聚宽原生或 `gta`/CSMAR 同源。

没有授权导出时状态保持 `NOT_RUN`，不得用模拟数据补位。

## 5. 历史版本认证

今天重新下载的历史序列属于 `current_query`。只有以下证据可计入历史版本认证：

- 当时保存的不可变查询快照；
- 供应商提供的修订版本归档；
- 发行人、交易所或指数公司的原始公告文件。

每个字段、证券和 as-of 组都达到历史版本要求后，报告才允许将
`authenticated_historical_vintages` 写为 `PASS`。当前试跑没有达到该条件。

## 6. 运行入口

只读试跑：

```powershell
$env:NO_PROXY='finance.sina.com.cn,quotes.sina.cn,stock.finance.sina.com.cn'
.venv\Scripts\python.exe scripts\pilot_csmar_akshare_cross_validation.py `
  --symbols 600000,000001,000002 `
  --start 2026-09-07 --end 2026-09-11 `
  --akshare-backend sina `
  --out certalpha_runs\data_cross_validation_20261023\pilot_v1
```

对任意已规范化 JSONL 重新判定：

```powershell
.venv\Scripts\python.exe scripts\cross_validate_data_sources.py `
  --observations <observations.jsonl> --out <report.json>
```

报告返回非零状态表示发现冲突或独立来源不足，不是脚本崩溃。

## 7. 聚宽授权环境导出器

仓库已提供 `scripts/export_joinquant_validation.py`，覆盖未复权 OHLC、成交量、成交额、
停牌、`is_st`、历史指数成分、历史行业成分、显式 as-of 财务查询和上市退市信息。
每次调用的 API 名、参数、SDK 版本、导出 UTC 时间以及每个原始 CSV 的 SHA256 都写入
`manifest.json`；未复权行情同时转换为现有比较器可直接读取的
`observations_joinquant_price.jsonl`。账号和密码只从环境变量读取且不会进入产物。

授权环境示例：

```powershell
$env:JQDATA_USER='<授权账号>'
$env:JQDATA_PASSWORD='<授权密码>'
.venv\Scripts\python.exe scripts\export_joinquant_validation.py `
  --securities 600000.XSHG 000001.XSHE 000002.XSHE `
  --start 2026-09-07 --end 2026-09-11 `
  --asof-dates 2026-09-07 2026-09-11 `
  --indexes 000905.XSHG `
  --industries C17 C26 J66 `
  --out certalpha_runs\data_cross_validation_20261023\joinquant_export_v1
```

本机没有聚宽授权账号，因此当前状态仍是 `NOT_RUN_REQUIRES_LICENSED_JQDATA_EXPORT`；
导出器存在不等于聚宽证据已经形成。

导出完成后，把 `observations_joinquant_price.jsonl` 与同范围的 CSMAR、AKShare 观察合并
成一个 JSONL，再运行 `scripts/cross_validate_data_sources.py`。这里的规范化只覆盖可安全
对齐的行情与停牌字段；财务、行业和指数成分保留原始文件，必须先明确报告期、公告可得
时间、分类体系和指数身份后才能进入统一比较，避免错误拼接。

