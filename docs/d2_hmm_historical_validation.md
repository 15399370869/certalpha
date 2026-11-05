# HMM 历史验证与 D2 因子名单

## 证据边界

`scripts.run_hmm_historical_validation` 从 CSMAR 的沪深 300 日收盘价和独立的 Baostock 交易日历重放 2017-01-03 至 2025-12-31 的 HMM。仅输出 2024-01-02 至 2025-12-31 的逐日观察。每个交易日使用前 252 个有效特征日训练，20 个交易日重新拟合一次；标签降级和连续确认沿用已存在的研究协议。

该区间已在 `holdout_consumption_registry.json` 登记为使用过的区间，报告固定标识 `EXPOSED_HISTORICAL_WALK_FORWARD`。它检验数据和时序实现，不能作为新的独立样本外确认，也不会产生交易许可。

运行示例（在仓库根目录执行）：

```powershell
python -m scripts.run_hmm_historical_validation --root <研究数据目录> --out <新的输出目录>
```

输出 `report.json` 包含原始文件哈希、日期和收盘价检查、训练时间边界、状态覆盖以及 D2 指标待验证状态；`observations.json` 保存逐日状态，均不可覆盖旧报告。运行目录还保存重放用的 `market.csv` 和 `calendar.csv`。

## D2 因子调入、调出

`scripts.manage_d2_factor_roster` 从输入清单中的完整因子目录建立名单。每次调入或调出生成新版本，记录因子 ID、原因、上版哈希以及完整目录哈希。因子仍属于原目录，只改变下一次 D2 研究运行的活动名单；旧指标和旧报告保持原义。

```powershell
python -m scripts.manage_d2_factor_roster --input-manifest <输入目录/manifest.json> --roster <新名单.json> --action init
python -m scripts.manage_d2_factor_roster --input-manifest <输入目录/manifest.json> --roster <已有名单.json> --action exclude --factor-id <因子ID> --reason <原因>
python -m scripts.manage_d2_factor_roster --input-manifest <输入目录/manifest.json> --roster <已有名单.json> --action include --factor-id <因子ID> --reason <原因>
```

使用名单重新运行当前 D2 开发协议时，必须同时提供 `--factor-roster` 和 `--data-gate`。数据门禁必须是 `d2-stock-data-validation/v1`、`PASSED`，与输入清单和面板哈希一致，并明确通过历史时点、复权及股票生命周期检查。运行报告绑定名单版本与门禁文件哈希。当前股票级数据尚未通过这些检查，因此不更新 D2 因子 IC、收益或换手率，也不发布新 D2 指标。当前 D2 v2 协议仍限定日期不晚于 2023-08-31；2024–2025 年因子指标还需要经过数据门禁后建立对应的前向历史验证协议和输入包，不能用本名单操作绕过日期限制。

在源数据验证完成前，不能通过缩小股票池、忽略缺失股票或手填通过状态取得新指标。先完成数据来源、日期、成分股生命周期、复权、历史时点和收益标签检查，再重新运行 D2，最后查看报告中实际股票池、区间、成本、协议和代码及数据版本。
