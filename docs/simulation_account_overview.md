# 模拟账户连续收益接入

网站的“账户概览”默认读取全市场历史回放的已验收账户，并按估值日期叠加后续回测结果。2026-11-03 是信号和本金起点；2026-11-04 是首次模拟成交与结算；2026-11-05 的已核验持仓估值已并入同一批账户。独立的“11 月 5 日样本外持仓回放”图表已从页面移除。

后续单日回测完成后，生成 `account-replay-update/v1` JSON，使用 `python scripts/publish_account_replay.py --input <结果文件>` 追加。网页自动读取 `certalpha_runs/simulation_dashboard/account_updates/YYYY-MM-DD.json`，更新账户概览的累计收益分布、账户表和单账户权益曲线。发布程序先核对来源报告的 SHA-256、已完成状态、历史回放边界、估值日及账户数，再逐账户核对前日权益；已有日期不覆盖。输入示例：

```json
{
  "schema": "account-replay-update/v1",
  "day": "2026-11-06",
  "previous_day": "2026-11-05",
  "source": {"path": "<已完成回测报告的绝对路径>", "sha256": "<该报告的 SHA-256>"},
  "accounts": [
    {"account": "<原账户 ID>", "previous_equity_cny": 10000000.00, "equity_cny": 10100000.00}
  ]
}
```

`source` 对应的回测报告须包含 `status: REPLAY_COMPLETED`、`formal_forward_evidence: false`、`factor_count` 及与 `day` 相同的 `valuation_date` 或 `execution_day`。`accounts` 必须覆盖该回放的全部原账户，逐一沿用账户身份和上日权益。订单和持仓明细仍以其各自标明的已验收执行日为准；仅有权益更新不得冒充新的成交或新的持仓。新增因子账户需另建独立回放序列，不能混进这 455 个原账户的连续收益。正式前向账本仍由前向账户入口展示，历史回放不得回写为当日封存信号。
