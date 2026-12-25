# CertAlpha 免费因子知识中心

在工作台的知识库页面展开“因子知识中心”。本地检索读取已保存的样本和探索预筛记录。在线检索会向相应公开来源发送检索词、DOI 或查询条件，结果暂时显示在页面。请避免在搜索框输入私人研究内容。页面不会调用大模型，也不会提交正式试验。

## 如何更新

在 certalpha 根目录使用本地虚拟环境。按需要逐条执行。命令使用公共接口，不需要付费密钥。

```powershell
.venv/Scripts/python.exe -X utf8 scripts/free_research.py catalog
.venv/Scripts/python.exe -X utf8 scripts/free_research.py markets
.venv/Scripts/python.exe -X utf8 scripts/free_research.py verify
.venv/Scripts/python.exe -X utf8 scripts/free_research.py papers "asset pricing" --check-first-pdf
.venv/Scripts/python.exe -X utf8 scripts/free_research.py disclosures relation 2026-01-01 2026-12-10 --page 1
```

检索失败或限流请按来源查看状态。工件位于 `.runtime/research_sources`。同一查询刷新后请按采集时间和文件摘要核对版本。发布副本通过工作台的运行目录联接定位共享缓存。

## 怎样使用证据

- [北大目录](https://www.gsm.pku.edu.cn/finvc/info/1028/1145.htm)的已核对条目保存在 `profiles/free_research/pku_index.json`。目前只有五组标识，缺少价值与成长组和组合收益数据，文件名冲突仍待复核。
- [OSAP](https://github.com/OpenSourceAP/CrossSection/blob/master/SignalDoc.csv) 包含对照项。四条 A 股字段建议须另核价格复权、交易日和形成期。代码链接按采集时的提交固定。
- [JKP](https://jkpfactors.com/data) 采用中美同一因子共同有数据的月份与封顶市值权重。均值不能代替本地股票池、交易成本及独立样本外检验。
- 论文按 DOI、题名与版本去重。三个目录关联的是各自的来源论文，参考文献链接仅表示引用。撤稿和更正标记可能缺失。带版本的 arXiv PDF 只核首页题名并保存文件和逐页文本摘要值。
- 巨潮资讯的公告与投资者关系记录按页采集。披露日、可用时点及实际采集时间分别看待。缺乏当时可得证据的资料只作研究线索。
- 预筛前的同公式、同结构不同窗口、同机制提示仅供检查。原有精确去重规则继续生效。运行异常不能证明研究假设失效。

## 预期数据

仅使用本机已有授权归档。原始 AF_Forecast 保持不变。`scripts/recover_forecast_dates.py` 接受登记过的源压缩包路径，逐行核对已存分片后另存 Fenddt，读取时核验原文件及日期文件摘要。新导入保留字符串日期。

在 t 日收盘后，过去 90 个自然日取 (t−90, t]。rpt_cnt_3m 统计每股按 ReportID 首次披露去重的报告数，report_active_days_90d 统计其不同披露日数。eps_fwd 只取预测期末为当年 12 月 31 日的记录，按机构取窗内最新有效预测后计算中位数，同机构最新日冲突则剔除该机构。首条报告之前保持缺失。新的字段口径与旧实验分开比较。
