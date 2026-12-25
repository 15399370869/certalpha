# 因子平台提交闸门 v1

状态：`factor-submission-gate/v1`，只读评估器。  
代码：`certalpha/submission_gate.py`；CLI：`scripts/factor_submission_gate.py`；测试：`tests/test_submission_gate.py`。

## 1. 定位

这是**平台提交前**的资格闸门，不是：

- `prescreen` 的替代品：便宜预筛只看因子级 RankIC/ICIR/覆盖率/换手，明确禁止在因子级使用 Sharpe/MDD；
- `factor_verdict` 的替代品：六类终审仍负责统计、经济、稳健、前视、可复现、多重检验的最终三态；
- 收益保证或实盘授权。

通过本闸门只表示：输入的组合级证据达到平台提交门槛。它不证明未来有效，也不把因子升级为正式证据。

## 2. 判定规则

### 硬门槛

| 检查 | 通过条件 | 缺失时 |
|---|---|---|
| `sharpe_min` | 年化 Sharpe `>= 1.25` | `INSUFFICIENT` |
| `fitness_min` | Fitness `>= 1.0`；公式 `Sharpe * sqrt(abs(Returns) / max(Turnover, 0.125))` | `INSUFFICIENT` |
| `self_correlation_max` | `abs(self_correlation) < 0.7` | `INSUFFICIENT` |
| `segment_stability` | 至少 75% 的独立子段 Sharpe 为正；默认 4 段中至少 3 段 | `INSUFFICIENT` |
| `parameter_sensitivity` | 参数档 `0.8/0.9/1.1/1.2` 中最多 1 个失效；失效 = Sharpe <=0 或 < 0.5×基准 Sharpe | `INSUFFICIENT` |
| `data_version_stability` | 数据版本切换前后秩相关 `>= 0.7` | `INSUFFICIENT` |
| `incremental_correlation` | `abs(max_ic_corr) < 0.7`；`0.5–0.7` 返回 `REVIEW`，不自动提交 | `INSUFFICIENT` |
| `residual_ic_significance` | 残差 IC `> 0`，且 `t >= 2` 或 `p <= 0.05` | `INSUFFICIENT` |

`segment_stability` 的“75%”和 `parameter_sensitivity` 的“最多 1 个失效”是**可执行的默认口径**；用户原文只给了方向，没有给具体数值。两者都集中在 `SubmissionThresholds`，可以显式覆盖，但覆盖必须记录。

### 只记录、不判定

`returns`、`turnover`、`max_drawdown`、`margin` 进入 `informational`。原文没有给这些指标的硬阈值，本闸门不擅自发明。`returns`/`turnover` 只在能计算 Fitness 时参与公式。

## 3. 输入约定

- `sharpe`、`fitness`：年化、十进制比率；
- `returns`：年化十进制收益，`0.15` 表示 15%；
- `turnover`：日均换手小数，`0.20` 表示 20%；
- correlations：取绝对值判断冗余；
- `segment_sharpes`：至少 4 个独立子段；
- `param_sharpes`：键为 `0.8/0.9/1.1/1.2`，值为对应参数档 Sharpe；
- `residual_ic_t` 与 `residual_ic_pvalue` 至少给一个，否则“残差 IC 为正”也只能判 `INSUFFICIENT`。

示例：

```json
{
  "sharpe": 1.5,
  "returns": 0.15,
  "turnover": 0.20,
  "self_correlation": 0.30,
  "segment_sharpes": [1.1, 1.3, 1.0, 0.8],
  "param_sharpes": {"0.8": 1.2, "0.9": 1.4, "1.1": 1.3, "1.2": 1.1},
  "data_version_rank_corr": 0.85,
  "max_ic_corr": 0.30,
  "residual_ic": 0.01,
  "residual_ic_t": 2.5,
  "max_drawdown": -0.12,
  "margin": 0.001
}
```

```powershell
python scripts/factor_submission_gate.py --input metrics.json
python scripts/factor_submission_gate.py --input metrics.json --json --out gate.json
```

## 4. 状态合成

优先级：

```text
FAIL > INSUFFICIENT > REVIEW > PASS
```

- `FAIL`：任一硬门槛明确未达；
- `INSUFFICIENT`：缺输入、Fitness 输入不一致、残差显著性无法判断；
- `REVIEW`：仅剩 0.5–0.7 的相关性灰区，需要人工逻辑判断；
- `PASS`：全部硬门槛有证据且达标；`auto_submit_allowed=True`。

任何非 `PASS` 状态都不得自动提交。

## 5. 与现有代码的关系

- `certalpha/prescreen.py`：仍是因子级便宜预筛，不引入 Sharpe/MDD；
- `certalpha/factor_verdict.py`：仍是终审协议，经济类净 Sharpe 门槛为 `>=0.5`，不是平台 `>=1.25`；两者不能互相替代；
- 本闸门是平台提交层，输入必须来自组合回测/因子库相关性/正交化报告，而不是从 IC 序列臆造。

## 6. 限制

- 当前不计算层次聚类、正交化或数据版本切换；这些必须由上游工件提供，闸门只做证据判定。
- 默认参数敏感性网格沿用 `factor_verdict` 的 `0.8/0.9/1.1/1.2`，不是平台官方参数。
- 平台条款可能变化；阈值集中在 `SubmissionThresholds`，变更需新版本并留痕。
- 未接入自动生成管线；接入点应在组合回测和 `factor_verdict` 之后、提交动作之前。
