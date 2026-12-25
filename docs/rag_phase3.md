# 第三期研报检索与因子生成

## 适用范围

2026-12-12，用户在对话中要求实施第三期优化。版本 v3 以三组生成比较、盲评、可选本地检索模型及证据追溯为范围。保留线上默认检索和封存数据边界。所有新运行记录位于 certalpha_runs/rag_phase3，模型只放在 certalpha_runs/rag_models_v3。两者均不纳入 Git。

原财大接口方案在首个请求之前因外发授权限制被拒绝，根目录的 plan.json 仅是未执行的设计。实际运行的登记文件为 [本地实验计划](../certalpha_runs/rag_phase3/local_qwen3/plan.json)。三组使用同一个 Qwen3-0.6B，关闭思考与采样，一批贪心生成。每轮的检索问题相同，不传历史反馈。每个槽位先预留，只生成一次。不得将该结果与之前 DeepSeek 的运行混为同一组模型对照。

历史实验依赖的 research_comparison.py 与当前验证程序发生同名冲突。经哈希核对，取 ecf19a3 中的原始文件另存为 research_comparison_v1.py，旧实验工具明确引用该模块。原有 validation_study 和其依赖保持原路径。旧版模块保留原字节以便复核，仅使用其数据、评分与核算函数。

## 查阅记录

- [预登记纯 JSON 主结果](../certalpha_runs/rag_phase3/local_qwen3/report.md) 与 [逐次响应](../certalpha_runs/rag_phase3/local_qwen3/calls)
- [仅剥除完整代码围栏的事后诊断](../certalpha_runs/rag_phase3/local_qwen3/diagnostic.md) 与 [逐日明细](../certalpha_runs/rag_phase3/local_qwen3/diagnostic.json)
- [引用、历史失败与公式关系](../certalpha_runs/rag_phase3/local_qwen3/links.md) 与 [双向可查的本地证据图](../certalpha_runs/rag_phase3/local_qwen3/links.json)
- [离线检索对照](../certalpha_runs/rag_phase3/ranking/report.md) 与 [逐题排名](../certalpha_runs/rag_phase3/ranking/ranking.json)
- [盲评模板](../certalpha_runs/rag_phase3/ranking/judgements.json)

仅用已归档开发期的历史沪深 300 数据、2023 年收盘价成交协议与成本口径。报告内持仓及中性化比较使用同一组有效公式。样本和分母不因解析失败或无效引用而重抽。事后诊断中的可回测数只看公式，完整输出另行检查。方向检查由原始观测量到因子定义再到合成符号逐项核验，不能代替经济假设的独立人工评审。新旧公式的同类判断只看特征和符号，不表示市场机制相同。所有结论仅供开发。

## 本地模型和隔离

模型目录下的 generator 对应 Qwen/Qwen3-0.6B，版本 c1899de289a04d12100db370d81485cdf75e47ca。encoder 对应 BAAI/bge-small-zh-v1.5，版本 7999e1d3359715c523056ef9478215996d62a620。reranker 对应 cross-encoder/mmarco-mMiniLMv2-L12-H384-v1，版本 1427fd652930e4ba29e8149678df786c240d8825。下载时核对公开仓库版本和文件摘要。推理只读本地权重，不执行远程代码。

本地向量比较只使用有模型摘录权限的文献。LocalSearch.search 为原始实验组。LocalSearch.guarded_documents 额外保留同一返回数量下的第二期拒答与首位文献，专供后续开发。二者拒绝历史时点、字段检索与空查询，不授予实证支持权限。未接入线上默认路径。关闭本地实验入口即可停用该扩展。

## 核对与复现

从项目根目录执行以下命令，不访问外部服务，不重新生成候选。

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_rag_phase3
.\.venv\Scripts\python.exe -m certalpha.rag_trial_links --node v3/discovery-4
.\.venv\Scripts\python.exe -m certalpha.rag_trial_links --node report/ht_texts/ht19.txt
.\.venv\Scripts\python.exe -m pytest -q tests/test_rag_phase3.py tests/test_rag_phase2.py tests/test_research_comparison_v1.py
```

核对程序会重建原件索引，验证数据、版本、输入、响应摘要和引用位置，核对统计分母、报价标签来源和证据关联。模型和语料必须保留。重新生成仅适用于新登记的独立目录，既有目录禁止覆盖。独立环境的原始运行顺序为 certalpha.rag_trial prepare、certalpha.rag_trial generate、certalpha.rag_trial_report。诊断仅适用于本轮所有响应都被纯 JSON 检查阻断的情形。

盲评时只向评审提供 judgements.json 副本，隐藏 mapping.json 和已知排名。评审填写 reviewer 及各条 grade，0 为无关，1 为部分相关，2 为直接回答。保存副本为 reviewed.json 后运行以下命令。缺项、重复、问题或引文替换均不会输出完整评分。未出现任何相关候选的问题单独计入总题数，不参与可定义的 nDCG 均值。

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rag_phase3 --score reviewed.json
```
