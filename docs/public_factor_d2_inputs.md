# Qlib / RD-Agent 的 D2 开发训练输入

公开库提供的是公式定义。本地用已登记的 CSMAR 数据计算因子值，不下载第三方的成品回测收益，也不继承其有效性结论。

本入口是独立的开发特征包。已有正式因子库、原始 30 特征清单、D2 冻结协议和 sealed holdout 均不被改写。

## 来源

- Qlib：`microsoft/qlib@54355232463878d2eebb91fe0ee5fa7fa1f5976c`，`qlib/contrib/data/loader.py` 的 Alpha158 和 Alpha360 默认定义，直接做受限 AST 模板展开，不再借 RD-Agent 的字典替代 Qlib 原始目录。
- RD-Agent：`microsoft/RD-Agent@484776c211e4fbbeef03e0ec00d6bbee7362a4f4`，`rdagent/utils/qlib.py` 的 ALPHA20 / ALPHA158 字面量字典。
- 原文、MIT 许可证、commit 固定链接和文件 SHA256 保存在 `external_factor_registry/d2_public_v1/raw/`；每个输出包内也保留副本。
- 696 条来源记录保留别名。重复公式按表达式 AST 精确去重；跨库相同因子不当成新的独立因子。

## 数值与时间口径

`scripts/build_public_factor_inputs.py` 使用 `certalpha.pku_data` 的已登记开发面板。默认数据为 `data/pku_csmar_after_close_dev_v6`，截止 2023-08-07；本入口拒绝指定 2023-08-08 或更晚的结束日期。

输入是已复权 OHLC 与登记成交量，信号时点为 after_close。当前日期的 `universe_member` 与正收盘价决定可用股票。滚动算子只使用当前及过去值；`Ref(x,n)` 仅允许正整数 n，`Rank` 是时序滚动排名，`Std` 使用 ddof=1。预热窗口沿 Qlib 使用 min_periods=1，不以未来数据回填。

算子由本地 pandas / NumPy 实现，并经标量 OLS、排名、极值、缺失值和历史前缀检查；尚未进行安装版 Qlib 的逐位数值认证。因此这些数值称为“按公开公式构造的本地特征”，不宣称完整复现官方数据集。CSMAR 复权、股票池和缺失语义的已知限制仍适用。

未登记 VWAP 的项单独阻塞，不能直接用成交额 / 成交量替代复权 VWAP。Alpha360 的 CLOSE0 和 VOLUME0 为结构性常数或近常数，不输入模型。

输出以逐日截面平均百分位排名映射到 [-1,1]，float32 保存。缺失值在特征文件中仍为 NaN，读取模型矩阵时才填 0；计算覆盖率以当日可用股票为分母。没有单因子 IC、收益或标签驱动的预筛。

标签单独形成：开发区间内 `close(t+5)/close(t)-1`，当日截面排名映射到 [-1,1]。末五日缺标签。预测样本资格只取决于当日状态，不因未来标签缺失而删除。标签口径不能自动等同于次日开盘成交收益。

## 构建和读取

在项目根使用项目 Python 3.12 环境：

```powershell
.\.venv\Scripts\python.exe scripts/build_public_factor_inputs.py --out certalpha_runs/public_factor_inputs/new_experiment
.\.venv\Scripts\python.exe scripts/check_public_factor_inputs.py
```

已有构建目录：`certalpha_runs/public_factor_inputs/qlib_rd_d2_20261030_v1/`。输出目录必须新建，禁止覆盖。

```python
from certalpha.public_factor_dataset import PublicFactorDataset

ds = PublicFactorDataset('certalpha_runs/public_factor_inputs/qlib_rd_d2_20261030_v1')
ids = list(ds.entries)  # 已去重特征，固定目录顺序
# 大股票池请按日期块读取，避免一次性载入整个多 GB 面板。
X, y = ds.rows('2020-01-02', '2020-01-31', ids, training=True)
X_predict, _ = ds.rows('2020-02-03', '2020-02-07', ids, training=False)
# X: MultiIndex(datetime, instrument) × feature_id；y 与 X 对齐。
```

读取时核验 manifest 和每个 Parquet 的哈希、路径和轴对齐。没有 READY manifest 的部分构建包不能作为训练输入。

小规模真实数据训练连通性检查：

```powershell
.\.venv\Scripts\python.exe scripts/smoke_public_factor_d2.py --inputs certalpha_runs/public_factor_inputs/qlib_rd_d2_20261030_v1 --out certalpha_runs/public_factor_inputs/d2_adapter_smoke_20261030_v1
```

该检查只使用固定目录前 8 个特征，2019 年 1 月训练、3 月预测，中间留出标签期限与额外隔离；不按结果挑特征，不报告经济有效性。

## 正式 D2 使用边界

新特征集合应记作独立特征组（例如 P），不能覆盖原 R/RA 实验身份。Ridge、LightGBM、CatBoost 等训练器可消费本读取器生成的 X/y，但需要新实验配置，原训练入口没有被悄悄切换。

每个外层折内再进行缺失策略拟合、特征筛选、去相关和调参；不得全历史先按 IC 选出最好因子。按标签期限清除训练/验证重叠，并按新协议保留 embargo。对大矩阵分块或使用磁盘数组。

本次数据已参与项目开发，历史切分结果只能标为开发诊断。独立历史与前向证据分别积累、分别报告；这些输入不自动成为已正式接受的基线因子，也不能据此计算有正式结论的 ΔU。

新入口的独立检查脚本与原测试清单分开运行，未重封存 `tests/test_inventory.json`；外部因子既有回归仍单独验证。
