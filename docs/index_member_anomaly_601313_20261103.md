# 601313 剔除前成员不存在：处置与定位

日期：2026-11-03。状态：异常阻断已实施；代码身份错配已定位；调整前后独立完整名单核对未完成。

## 已实施的运行规则

保留 CSMAR 原始记录：000852 / 2016-06-13 / 601313 / 调出 / 公告日期 2016-05-30。
原始 parquet、RESSET ZIP、快照源文件及活动快照注册表不修改。

回放输出为此事件增加 `REMOVE_ABSENT_MEMBER`、中文“剔除前成员不存在”和 `UNRESOLVED` 状态。
逐日输出 `acceptance_status`、`block_reason_codes` 和 `event_integrity_blocked_since`。
第一次无效变更之后，数量恢复也不能自动解除阻断；把查询开始日后移也不能隐藏此前错误。
只有有证据的新版本纠正，或从另行验收的独立完整快照开始一个新范围，才可以重新验收。新范围通过不能追认旧范围。

既有指数回测预检与严格成交执行器继续读取 `membership_complete`，因此受影响查询不能获得完整性通过。
本次没有启动网页回测、交易任务或重启服务。

## 本次定位出的具体矛盾

1. RESSET 2014 年 ZIP 中 `RESSET_IDXCOMPOWGH_2014_1.xlsx` 第 109576 行：指数 000852、日期 2014-12-31、证券 601360、名称三六零、权重 0.07%。已直接重读压缩包内原始 XLSX 行。
2. 该完整名单有 1000 个成员，包含 601360，不包含 601313。当前活动名单是这份来源的忠实提取，但历史代码身份尚未正确对齐。
3. CSMAR 的 2016-06-13 变更使用 601313。上传变更文件的 000852 和 399852 口径也都使用 601313；二者同属 CSMAR，不能充当两个独立来源。
4. 公司《2018年第一季度报告》第 3.2 节、第 7 页明确记录：2018-02-28 证券代码由 601313 变更为 601360。参见[发行人报告转载](https://money.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=4365763&stockid=601360)。

上述证据表明：该记录不是仅凭“601313 不在名单”就可以删除；应先解决 RESSET 历史名单代码与 CSMAR 当时交易代码之间的身份对应。没有证据说明需要删除另一只无关股票。

## 实测结果与边界

| 路径 | 区间 | 结果 | 结论 |
|---|---|---|---|
| 原始生产名单回放 | 2016-06-13—2016-12-30 | 138 个交易日为 1001；存在 remove_absent 601313 | BLOCKED |
| 仅内存映射 601360→601313 | 2015-01-05—2016-12-30 | 488 个交易日均为 1000；事件冲突为零 | DIAGNOSTIC_ONLY_NOT_ACCEPTED |
| 调整前后独立完整名单 | 2016-06-08 收盘 / 2016-06-13 收盘 | 当前材料未提供 | 未完成 |

诊断路径没有写入活动注册表，也没有发布更改后的快照。它说明一个身份映射可以解释该差额，不等于独立名单已核验、当时可交易或完整 PIT 通过。
此前 2015—2016-06-08 的数量及事件一致性通过仍仅适用于这两个检查项；新发现的代码身份问题意味着不能据此宣称该段历史证券身份全部正确。

三个 CSMAR 权重 ZIP 的既有全表扫描覆盖 5,752,851 条原始记录，但 000852/399852 及 000300/399300 的目标记录为零。本次重新计算三个原 ZIP 的 SHA，确认与扫描记录一致后复用其范围结论。RESSET 2014 年末名单不是 2016 年调整前后的独立名单。

## 交付与复核

工件目录：`certalpha_runs/index_member_anomaly_20261103_v1/`。

- `reconciliation_final/original_remove_record.json`：保留的原始调出记录。
- `reconciliation_final/original_resset_row.json`：直接读取的 XLSX 单元格、行号和源摘要。
- `reconciliation_final/production_audit.json`、`daily_acceptance.csv`：正式原始输入回放及逐日阻断。
- `reconciliation_final/shadow_diagnostic.json`：仅供诊断的映射结果。
- `reconciliation_final/independent_roster_availability.json`：名单缺口及文件范围核对。
- `reconciliation_final/case.json`：案件状态、版本摘要及未完成项。
- `regression_final.xml`：62 项相关测试通过；不属于投资效果验收。

复跑命令：

```powershell
.venv\Scripts\python.exe scripts/audit_601313_membership.py --output certalpha_runs/index_member_anomaly_20261103_v1/new_run --prior-inspections "C:\Users\17479\Documents\Codex\2026-10-09\d3-freeze"
```

输出目录必须不存在，以保留旧证据。命令退出成功仅表示诊断和工件写入完成；正式验收结果必须读取 `case.json`，其状态保持 BLOCKED。

下一项所需材料是 000852 或 399852 在 2016-06-08 和 2016-06-13 收盘的完整 1000 名单（含来源、日期与证券代码口径）。若采用其他邻近日期，还需绑定期间全部变更；不能用当前变更表反推名单后再拿它证明当前变更表。
