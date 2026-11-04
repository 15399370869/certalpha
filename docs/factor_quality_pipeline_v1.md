# 因子预处理与组合比较 v1

## 批准与范围

批准依据：用户在本次对话回复“按以下顺序推进”，对应预处理配置、同口径开发比较、组合比较、新协议前向登记四步。实施记录日期：2026-11-04。任务分支 `feature/factor-quality-pipeline-v1`。不改写既有冻结协议、前向名单或生产运行数据。

目标：将行业/市值处理和组合方法变成显式、可重算、保留全部失败记录的开发配置。对原始行情的历史可得性、实际开盘成交、税后真实账户收益不作新增认证。没有通过确认的候选不能进入新前向登记。

| 顺序 | 实现和接口 | 验证与退出条件 |
| --- | --- | --- |
| 1 | `certalpha/preprocessing.py`、`factor_postprocess.py`、`orchestrator.py`；`OrchestratorConfig.preprocessing` 或实验 JSON | OLS 正交性、缺失及小行业剔除、前缀重放、配置身份；新开发配置不得改写已登记确认协议或直接入池 |
| 2 | `factor_quality_experiment.py`；准备与运行 CLI | 固定表达式/数据/标签/成本/样本；21 次预算先登记再执行；账本校验；失败与成功一并保存 |
| 3 | `multifactor_portfolio.py` 的正交化/加权选项 | 未来标签扰动、对称变换的置换等变性、奇异矩阵中断、权重和变动上限；真实标签到达时间可单独传入 |
| 4 | 新候选须另走确认与前向注册入口 | 全链路确认、候选/基线身份与来源、冻结标准及输入凭证齐备后登记；只启动未来观察，不倒填历史到达日志 |

回退：停用新的可选 `preprocessing` 字段与新 CLI，即回到原有默认成交额代理/顺序正交化路径；不删除本轮实验记录，不回退或覆盖冻结台账。代码回退使用独立 Git revert，不重写历史。

## 预处理契约

```python
from certalpha.preprocessing import PreprocessingConfig
from certalpha.orchestrator import OrchestratorConfig

config = PreprocessingConfig(
    neutralization="industry_size",  # raw / amount_proxy / industry / industry_size
    winsorization="mad",             # none / quantile / mad
    mad_scale=3.0,                   # 未缩放的 median absolute deviation
    standardize=True,
    order="winsorize_neutralize_standardize",
)
cfg = OrchestratorConfig(preprocessing=config.snapshot()["parameters"])
```

新接口需要同轴 `universe_member`，行业模式还需 `industry`；行业加市值需真实 `float_mv`。代理模式用 `log(positive amount rolling mean)`，不标成真实市值。缺失/非有限值保留 NaN；真实因子零值保留。未知股票池状态直接拒绝。

逐日截面回归包含截距。行业缺失者不进入参考组；样本不足的小行业剔除并逐日报告。回归协变量标准化只是数值稳定化；不改变其回归空间。条件数超限、自由度不足、残差常数的日期标为不足，不制造有效残差。`neutralize_winsorize_standardize` 也可选，但后缩尾可能重新引入暴露，诊断会明确标注。

配置快照包含全部数值参数、顺序和缺失策略并计算 SHA-256。同一公式换参数属于新尝试。旧确认协议和旧开关与新配置冲突时明确报错。通过开发预筛时返回 `development_screened` / `needs_revision`，不会直接生成已通过证书。

这是 Python/实验 JSON 接口；尚未把新增选择器部署至线上工作台页面。

## 开发比较与数据范围

准备命令明确绑定原有开发期快照和结算包，再从本地 CSMAR 提取行业和真实流通市值。所有源文件在读取前记录哈希，读取后再次检查；没有网络下载和生产数据改写。

```powershell
python -m scripts.prepare_factor_quality_development --source-root "D:\Quantity Finance\ai挖掘因子\certalpha" --output "NEW_INPUT_DIRECTORY" --classification P0207
python -m scripts.run_factor_quality_experiment --manifest "NEW_INPUT_DIRECTORY/manifest.json" --output "NEW_EXPERIMENT_DIRECTORY"
```

每个输出目录只创建一次，不覆盖旧实验。初始固定名单为 5 日反转基线、20 日反转、20/60 日低波动；各自比较 raw、amount_proxy、industry、industry_size。所有版本先取不依赖未来标签的共同有效样本，同时保留各自原始覆盖。行业内 IC、规模相关、行业均值偏离、未年化 ICIR、有效截面数和真实模拟成交账本分别报告。

开发数据包含 2021-11-01 至 2023-08-31 的预热区。预处理比较/组合评价的共同统计与成交窗口从 2022-08-08 开始；前面的开发数据用于训练和滚动窗口。5 日标签为复权 `close(t+5)/open(t+1)-1`。标签缺失只影响评价，不参与交易选择。单因子共同样本范围与组合三因子共同样本范围可能不同，报告均须保留范围说明。

原默认 P0203（申万2011版）覆盖仅 66.26% 的 134700 个股票池有效观测。P0218 的覆盖虽完整，但库中存在该体系对 2020 年生效日期的记录，不能仅凭覆盖率推定历史可得性。本轮在查看收益前改用 **P0207（证监会2012版）**，覆盖 100%，不混拼体系。市值缺失 71 个股票池有效观测，不填零。`Dsmvosd` 从千元乘 1000 转为元。任何体系的公告到达时间均未得到历史凭证；结果仍属开发探索。

执行参数：100 万元初始资金、Top 30、5 日调仓、1% 参与率，沿用现有 floor 零碎股模拟协议；两档压力分别额外 1 / 2 跳、历史量容量乘 0.1、高开阈值 3%。成本只有完整账本通过校验才标为 `simulated_fill_ledger`；否则 `unknown`。收益按交易成本后、投资者个别股息税前口径。比较使用 `compare_execution_journals` 校验日历、资金、数据、成本及规则一致，不使用目标权重收益冒充成交收益。

## 组合方法与时间边界

`CombinationProtocol.orthogonalization` 支持 `none / sequential / symmetric`，默认仍为 sequential；加权支持原有 equal/icir/risk_parity 与新增 max_icir。本次五组为：无正交等权、顺序正交等权、对称正交等权、无正交单因子 ICIR 权重、对称正交约束最大 ICIR。

对称正交用训练期信号 Gram 矩阵的对称逆平方根，不读测试收益。最大 ICIR 直接优化收缩 IC 协方差下的均值/波动比，并同时满足非负、和为1、单因子上限及权重变化上限；记录协方差条件数。它是训练期代理目标，不等于最大化实际净收益，也不保证优于等权。

`combine_walk_forward(..., label_available_at=...)` 接受与标签同轴的实际到达时间。缺失或未到达的训练截面不进入拟合；不足最少训练天数即中止。已有标签仍检查理论 horizon 与 embargo。时间戳按 UTC 解析；日期索引无时区时保守取 UTC 当日零时，调用者须明确决策时间语义。没有到达凭证的旧开发数据明确标为 `development_horizon_assumption`，不得称真实前向标签认证。

所有尝试先消费研究预算并写台账。无足够正向残差信息、矩阵病态、剩余因子不足或执行数据不足都保留失败；不为凑齐五条收益曲线放宽门槛。

## 前向登记门槛

本次结果中的 `formal_delta_u` 固定为空。开发期净增量即使为正，也不构成新候选正式通过；先完成新变换下的完整链路确认和协议登记，才能创建新的前向活动。历史行业/标签到达凭证缺失不得补写；新活动从实际冻结之后采集。已有候选继续原观察周期，不由本轮结果替换。126 个有效信号交易日与5日标签成熟按各活动原规则推进。

验证结果与实数比较见同目录的 `factor_quality_pipeline_v1_results.md`（实验结束后记录）。
