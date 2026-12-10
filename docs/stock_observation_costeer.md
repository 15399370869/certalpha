# 问股观察交接与 Co-STEER 因子开发

在挖因子主线打开「问股票」，完成「个股诊断」或「历史策略查询」，点击「附上这次观察」。工作台在原草稿后追加文字，同时附上可展开的引用卡。编辑文字不改变快照。移除引用只取消这次关联，保留已写入草稿的文字。本浏览器保存未发送的草稿。发送成功后，可在服务器保存的会话中回看原始引用。

服务器为每次观察保存原始请求、实际回执和 SHA-256。原件位于工作区的 `observations/<taskId>.json`，只按新编号创建。卡片展示标的、分析时点、子任务编号、数据版本、证据指纹以及快照哈希。策略问股缺行情证据时，数据版本显示 UNKNOWN，证据指纹为空。个股诊断显示归档运行版本和报告内容指纹，不能把该指纹解释为所有底层供应商原始数据的哈希。

客户端仅提交子任务编号和快照哈希。服务端重新读取原件、校验主线与快照，拒绝跨会话引用和历史时点或策略限定主线的附加操作。主线提交研究计划时可以关联这次观察，引用随计划一起计算哈希。后续批准的挖掘记录和回测报告可回看引用。迭代子智能体使用主线当前附上的观察，后续从该候选发起回测时保留来源。观察只作为研究线索，不授予预筛、确证或交易权限。

## Co-STEER

因子迭代在构建候选表达式时调用上游开发器，主线挖掘智能体可调用 `costeer_factor` 开发或修复表达式。每个请求处理一个研究假设，上限三轮。主线消息和迭代候选保存尝试过的表达式、合同或编译错误及最终状态，修改迭代公式会移除与旧公式绑定的开发回执。

上游来源为 [微软 RD-Agent 0.3.0 官方发行](https://pypi.org/project/rdagent/0.3.0/)。仓库内 `external/costeer/` 含原始 wheel、许可证和本机验证的依赖版本。启动时校验 wheel SHA-256。独立 Python 进程运行 `FactorCoSTEER.develop()`，项目接管模型接口和评估器。当前工作台模型提供 DSL 表达式，CertAlpha 只执行数据源字段检查和 AST 编译。不会运行模型生成的 Python，不加载外部 pickle，不访问收益标签。上游图检索使用本地哈希嵌入。运行内可以复用成功实现和错误反馈。跨运行的研究参考继续受项目已有的探索样本和父实验约束。

本机自动选择同级复现目录中的独立 Python。其他机器可用 `CERTALPHA_COSTEER_PYTHON` 指定解释器。以下命令在 CertAlpha 仓库根目录执行。新环境需要能够访问依赖包，工作台仍须配置它自己的模型供应商。缺依赖、模型错误或校验失败会报告给调用方。

```powershell
uv venv --python 3.12 .venv-costeer
uv pip install --python .venv-costeer/Scripts/python.exe -r external/costeer/requirements-win-py312.lock
$env:CERTALPHA_COSTEER_PYTHON=(Resolve-Path .venv-costeer/Scripts/python.exe).Path
```

自动化检查见 `tests/test_observation_costeer.py`。浏览器验收使用 `scripts/check_observation_handoff_ui.py`，读取本地构建并替换网络回执，无须询价、调用付费模型或运行金融回测。
