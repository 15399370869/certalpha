# 完整截断重算前视审计 v1

## 结论口径

旧 `lookahead.py/lookahead_v2.py` 证明的是受限公式相对于显式输入面板的前缀一致性，不能外推为清洗、选特征、PCA、训练、调参和组合均无前视。

`certalpha.full_pipeline_lookahead` 新增三条互补证据链：

1. 静态扫描：明确阻断负位移、居中滚动、封存区间选方向/参数；全样本分位数、缩放器/PCA/模型拟合、未来标签选特征列为必须复核项。
2. 动态完整重算：同一个 runner 分别接收完整数据和截至 `as_of` 的数据前缀，逐点比较所有必需中间工件。缺阶段、异常、随机性不确定都不是通过，而是 `not_evaluated`。
3. 人工选择审计：holdout 查看与之后的公式、方向、窗口、阈值、股票池、模型、成本和组合规则变更进入并发加锁、追加式 SHA-256 哈希链。查看后修改即失去“独立 holdout”资格。

## runner 合同

runner 签名为：

```python
runner(explicit_data: pandas.DataFrame, as_of: pandas.Timestamp) -> PipelineSnapshot
```

必须返回以下阶段：

`raw_data → universe → cleaned → filled → winsorized → standardized → neutralized → factor_value → cross_section_rank → selected_features → pca_features → model_prediction → signal → selected_assets → portfolio_weights`

并返回 `pipeline_version`、`random_seed`、`hyperparameters` 和 `training_end`。任何带日期索引的工件不得包含 `as_of` 之后的行，`training_end` 不得晚于 `as_of`。

## 运行

```bat
.venv\Scripts\python.exe scripts\audit_full_pipeline_lookahead.py ^
  --data <显式输入面板.parquet> ^
  --runner <模块:runner函数> ^
  --static <runner源码.py> ^
  --selection-audit <selection_audit.jsonl> ^
  --run-id <冻结campaign id> ^
  --out <full_pipeline_lookahead.json>
```

总判定只有在动态、静态、人工选择三项全部 `passed` 时才为 `passed`。静态扫描仍有人工复核项、未提供选择台账、缺少 runner 或重算不确定时，总判定为 `not_evaluated`，不得写成“未发现前视”。

## 边界

动态回放可以证明声明 runner 在抽样时点上对显式输入前缀不敏感；它不能凭同进程黑盒阻止任意 Python 代码偷偷读取外部完整数据。正式证据必须继续使用项目现有的隔离 worker、批次数据清单和文件 SHA 绑定。抽样通过也不是数学意义上的所有日期证明；关键发布批次应提高探针数，或在可承受时穷举全部有效日期。
