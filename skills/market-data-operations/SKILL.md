---
name: market-data-operations
description: 获取当日 A 股行情，核对跨源误差、公司行动与空记录，或准备有明确时间和股票池的全市场回放。
---
# 当日行情与数据核对

收到当日行情请求，先调用网页内置 market_snapshot，填写用户明确给出的带交易所后缀证券代码和目标交易日期。只有名称时先通过已连接供应商的代码搜索确认身份。不要把读过技能当成完成了数据请求。快照不能恢复未留存的任意历史时点。

工具回执必须保留供应商数据就绪时间、请求起止时间、请求代码、行数、原始响应摘要和每条校验结果。供应商整体就绪时间不是每只股票最后成交时间。盘中明确说截至抓取时点，不能说当天最终收盘。历史行情的数据日期、调整方式与快照分开核对。

阅读 [cross-validation](references/cross-validation.md) 后处理跨源误差。阅读 [corporate-actions](references/corporate-actions.md) 后处理无分红记录。全市场回放先阅读 [replay](references/replay.md)。供应商能力与认证见 hithink-finance 技能。PDF 证据阅读见 pdf-reading 技能。

网页 market_snapshot 目前仅查询同花顺原始价格快照，并执行日期、身份、数值和涨跌幅校验；不据此宣称已完成其他供应商交叉验证、交易准入或全市场回放。AKShare、BaoStock 用已有已授权采集器；缺依赖、失败、延迟或字段不支持时明确报告。
