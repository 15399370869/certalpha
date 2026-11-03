# factor_verdict_v1（v1.1.0 — AMD-1 修订：OP-8 σ_SR 源改真实 trials_sharpe_series，2026-10-16 裁定②；v1.0.0 冻结件保留于 factor_verdict_v1.md） 判定协议（在打开最终检验数据前签定）

| 项 | 值 |
|---|---|
| 协议 ID | `factor_verdict_v1` |
| 版本 / 状态 | `1.1.0` / **FROZEN**（2026-10-16；AMD-1 修订重签，v1.0.0 冻结件原样保留） |
| 机器配置件 | `docs/factor_verdict_v1_1.json`（唯一阈值事实源；v1.0.0=`factor_verdict_v1.json` 保留不覆盖） |
| 协议哈希 | `docs/factor_verdict_v1_1.json.sha256` = `e110e3a13e8c42cf4889919af38ff8005d742d41eff86e9965e9cd11ebf66f13`（v1.0.0 哈希 `e22a0ecd983c62ff…` 见 supersede 登记） |
| 判定引擎 | `certalpha/factor_verdict.py` |
| 合成对照测试 | `tests/test_factor_verdict.py`（37 例） |
| 签字 / 日期 | **留空待本人填写**（哈希门是签定的机器凭据；签字栏为纸面凭据） |
| 裁定依据 | 用户裁定 2026-10-16：「跳过裁定直接全量开工（协议+配置+引擎一次做完），我边做边报进度」 |

> **阈值性质声明（原样保留）**：六类阈值是建议冻结的新协议阈值，不声称现有代码已全部执行，也不是普适的行业标准。引用论文只作方法出处（FDR、DSR 见 §12）。

---

## 1. 目的与定位

本协议规定 CertAlpha 因子**最终检验**（final test）的判定规则、冻结字段、三态结论与执行顺序。
产出三件套，缺一不生效：

1. 规则与阈值正文（本文件）+ 机器配置件（JSON，含协议哈希 sidecar）；
2. 每次研究活动一份**不可覆盖的活动快照**（候选清单、公式哈希、预置方向、日期、成本、资金、尝试范围……），单独哈希；
3. 判定引擎（六类检查 → 条件级三态 → 类级三态 → 总三态），仅在双哈希门通过后才运行。

**六类检验的真实因子实施属于后续工作**；本阶段只交付规则、配置、引擎，并在合成阳性/阴性对照上证明判定器语义正确（合成对照不构成任何真实业绩证据，见 L-5）。

## 2. 硬闸与生命周期（机器强制，不靠自觉）

| # | 规则 | 强制点 |
|---|---|---|
| G1 | **计算协议哈希后，才允许打开最终检验数据** | `run_final_verdict()` 第一步即 `assert_final_data_allowed()`；协议或活动任一 sidecar 缺失/不匹配 → `ProtocolGateError` 拒绝运行 |
| G2 | 冻结件不可覆盖 | sidecar 用 `O_EXCL` 创建；同路径重写冻结件内容 → 拒绝 |
| G3 | **改公式、阈值或选择规则，必须建立新活动**；已查看的区间不能再作为它的独立终审 | 活动内嵌协议阈值副本 + 协议哈希；协议升版后旧活动校验必失败（测试 A5c） |
| G4 | **方向预先冻结，不得看完最终结果再翻转** | 引擎只从活动快照取 `direction_per_candidate`；evidence 携带的任何方向字段被结构性忽略（测试 A6） |
| G5 | 最终检验失败摘要不得回流同一区间下一轮搜索 | 流程纪律（§7）+ 活动 `opened_intervals` 登记已查看区间 |
| G6 | 真实活动冻结前第 0 步查 holdout 消耗登记 | 查 `certalpha.holdout` 全局 registry（重叠 ≥50% 扫描）；「某区间未被消耗」不得当既成事实（L-4） |
| G7 | 台账不完整时多重检验类只能「证据不足」 | `ledger_complete=false` → 证据不足，不推定通过 |

## 3. 活动快照冻结字段清单（每次研究活动一份）

`write_activity_snapshot()` 写入并哈希；`thresholds_embedded` 与 `protocol_sha256` 由引擎注入，不许手工填。

| # | 字段 | 内容 |
|---|---|---|
| 1 | `candidates` + `formula_hash` | 候选清单及公式哈希（AST/表达式指纹） |
| 2 | `direction_per_candidate` | **预先确定的因子方向**（+1/-1，引擎唯一方向源） |
| 3 | `universe` | 股票池（含 PIT/幸存偏差口径） |
| 4 | `explore_window` / `final_window` | 探索与最终检验日期区间 |
| 5 | `label_spec` | 标签定义与成交时点（horizon / label_timing / trade_timing） |
| 6 | `embargo_days` | 边界隔离天数 |
| 7 | `rebalance_rule` | 调仓规则（频率、分组方案） |
| 8 | `costs` | 逐项成本（佣金/印花税/滑点/冲击模型） |
| 9 | `target_capital` | 目标资金规模 + 参与率上限 + 成交率上限 |
| 10 | `thresholds_ref`（=协议哈希）+ `thresholds_embedded` | 六类阈值快照，与协议现值逐字段一致才放行 |
| 11 | `seeds` | 随机种子清单 |
| 12 | `code_version` / `data_version` | 代码与数据版本（git head、面板哈希） |
| 13 | `attempt_scope` | **计入多重检验的全部尝试范围**（含失败与未入选；跨会话完整） |
| 14 | `explore_ic_original` | 原参数探索期 IC 锚（稳健类 0.5× 相对条的分母） |
| 15 | `opened_intervals` | 已查看区间登记（G3/G5：这些区间不能再作独立终审） |

## 4. 六类判据（冻结阈值）

| 类 | 通过条件；触犯则失败 | 证据不足的情形 |
|---|---|---|
| **统计** | 按冻结方向计算的最终检验平均 RankIC **> 0**；考虑日度相关性的 HAC 统计量 **≥ 2**；对本次冻结候选全集校正后 **FDR q ≤ 0.05**（BH 法）。FDR 的候选范围必须包含失败及未入选的实际尝试，不能只取赢家 | 有效日期或截面不足（<60 个有效日）、候选全集不完整、统计量无法稳健估计。方向不得看完最终结果再翻转 |
| **经济** | 在冻结的组合与成交规则下，**扣费后多空收益的 HAC 95% 置信区间下界 > 0**、年化净 Sharpe **≥ 0.5**，且目标资金规模下满足冻结的参与率与成交率上限 | 未预先填写目标资金规模、缺订单规模或成交数据、成本模型无法估计冲击。现有"扣费后 IC"不能替代净组合收益 |
| **稳健** | 预定的 **4 个连续时间子段中 ≥3 个有效**；参数为原值的 **0.8、0.9、1.1、1.2 倍**时，**至多 1 个**出现预定失效定义；行业与市值有效分组中 **≥2/3 同向**，且没有统计显著的反向大组 | 子段或分组样本不足；参数不可扰动时须证明"不适用"并记录（证明 ≥10 字），不能伪造一个参数族，也不得无证明豁免 |
| **前视** | 因子截断重算一致（max\|diff\| ≤ 1e-10）；所用原始字段和股票池通过历史 *as-of* 可用性核对；同版本检测器必须抓到已知前视阳性对照 | 缺字段发布日期、修订版本或历史股票池证据、缺检测器版本记录。**阳性对照没被抓到是失败；被抓到是检测器通过** |
| **可复现** | 以冻结的数据、代码、依赖和种子，在干净环境独立重跑，逐日输出（\|diff\| ≤ 1e-9）及最终判定（逐字一致）在预定数值容差内一致 | 输入版本取不回或环境证据不全；**版本齐全但重跑不一致 = 失败**（版本与活动不符同样=失败） |
| **多重检验** | 用**扣费后策略日收益**计算的 DSR 概率 **≥ 0.95**，试验数来自跨会话的完整台账 | 台账不完整、试验数缺失、真实 Sharpe 横截面缺失（`trials_sharpe_series` 有效读数 <5；裁定②：候选 ICIR 横截面不得替代）、或以 IC 序列冒称净策略收益 DSR（**当前 IC 序列 DSR 只能作因子诊断**） |

稳健类有效性定义（冻结，终检期照此判定不得重新选比例）：
**有效 = 按冻结方向 IC > 0 且 ≥ 0.5 × 原参数探索期 IC**；子段与参数档共用这一条（参数档的"预定失效定义"即不满足此条，见 OP-3）。

## 5. 三态合成

- **失败（fail）**：任一（证据充分的）必选条件未达 / 明确前视 / 版本不符 / 重跑不一致；
- **证据不足（insufficient）**：无明确失败，但至少一项必选检查缺数据、样本量或完整台账；
- **通过（pass）**：所有适用必选检查均有证据且全部达标。

合成优先级：`fail > insufficient > pass`；类内条件级合成同优先级。
"不适用"必须带证明并记录；证明缺失 = 证据不足，**不得推定通过**。无适用检查 → 证据不足（防御分支）。

## 6. 引擎接口与 evidence 模式

```python
from certalpha.factor_verdict import (
    freeze_protocol, verify_protocol,             # 协议哈希门
    write_activity_snapshot, verify_activity,     # 活动快照门
    assert_final_data_allowed,                    # 终检数据硬门
    run_final_verdict,                            # 终检入口：双门 → 六类 → 三态
    check_statistical, check_economic, check_robustness,
    check_lookahead, check_reproducibility, check_multiplicity,
    benjamini_hochberg, compose_verdict,
)

verdict = run_final_verdict(protocol_path, activity_path, evidence)
# → {protocol_sha256, activity_sha256, verdict: pass|fail|insufficient,
#    verdict_zh: 通过|失败|证据不足, checks: [{category, state, conditions:[{id,state,detail,metrics}]}]}
```

evidence 必备键（真实因子实施时由工件适配层填充；本阶段仅合成数据）：

| 类 | 键 |
|---|---|
| 统计 | `ic_series_final`（**未定方向原始序列**）、`candidate_universe{target,pvalues,universe_complete,includes_failures}`、`target_candidate` |
| 经济 | `net_ls_returns`（扣费后多空日收益）、`participation_pct`、`fill_rate_pct`（上限来自活动 `target_capital`） |
| 稳健 | `subsegment_ics[4]`、`param_ics{0.8,0.9,1.1,1.2}`、（可选 `param_not_applicable{claimed,proof}`）、`group_ics{industry,size}` |
| 前视 | `truncation{consistent,max_abs_diff}`、`asof{all_available_asof,fields_audited,violations}`、`positive_control{injected,detected,detector_version}` |
| 可复现 | `versions{code_version,data_version,deps_lock,seed}`（须与活动一致）、`rerun{max_abs_diff,verdict_match}` |
| 多重检验 | `source="net_returns"`、`net_strategy_returns`、`n_trials`、`ledger_complete`、`trials_icir_series[≥5]` |

分组条目两种给法均接受：`{"ic_series": [...]}` 或 `{"mean_ic_raw": x, "valid_days": n}`。
**反向大组**必须给逐日序列（否则显著性判不了 → 证据不足）；小组只给聚合均值可以。

## 7. 执行顺序（不可乱）

1. **探索数据 + 合成阳性/阴性对照测试判定器** ← 本阶段（判据 A1–A9）；
2. **冻结协议与候选**：真实活动快照 + 双哈希落盘，且先查 holdout 消耗登记（G6）；
3. **一次性运行最终检验**：`run_final_verdict`，双门不通过根本跑不起来；
4. **输出三态结论**：失败摘要不回流同一区间的下一轮搜索（G5）；改规则 = 新活动（G3）。

## 8. 工件布局

```
docs/factor_verdict_v1_1.json          # 机器配置（阈值唯一事实源, FROZEN, v1.1.0）
docs/factor_verdict_v1_1.json.sha256   # 协议哈希 sidecar（O_EXCL 语义: 本件为 AMD-1 升版本重签）
docs/factor_verdict_v1.md              # 本正文（人读件）
docs/factor_verdict_v1.md.sha256       # 正文哈希 sidecar
docs/evidence/factor_verdict_v1/       # 构建与验收证据
certalpha/factor_verdict.py            # 引擎
tests/test_factor_verdict.py           # 合成对照测试（37 例）
<activity>.json + <activity>.json.sha256   # 每次研究的活动快照（未来）
```

## 9. 数学口径

- **HAC**：Newey-West，Bartlett 核，自动滞后 `L = floor(4·(n/100)^(2/9))`；`σ² = γ₀ + 2Σ(1−k/(L+1))γ_k`，`se = √(σ²/n)`。复用 `certalpha.holdout._hac_se`（与封存段终审同源）。
- **经济 CI**：`mean − z₀.₉₇₅·se_HAC > 0`，`z₀.₉₇₅ = 1.95996…`；年化 Sharpe `= mean/std·√252 − rf`，`rf = 0`。
- **FDR**：Benjamini-Hochberg step-up，`q_(i) = min_{j≥i} (m/j)·p_(j)`，封顶 1。
- **DSR**：`sr0 = σ_SR·[(1−γ)z₁ + γ·z₂]`（`z₁ = Φ⁻¹(1−1/N)`，`z₂ = Φ⁻¹(1−1/(Ne))`，γ=欧拉常数），含偏度/峰度修正；`P(DSR ≥ 0.95)` 判通过。复用 `certalpha.fullcheck.deflated_sharpe`；`σ_SR` 必须由**真实同批试验 Sharpe 横截面**估计（证据字段 `trials_sharpe_series`，每试验扣费后日频 Sharpe，≥5 个有效读数）；不可得 → 条件不足、不出有效 DSR 裁决；候选 ICIR 横截面不得作替代（OP-8，裁定② 2026-10-16，协议 v1.1.0/AMD-1）。
- **稳健有效性**：`有效 ⇔ 方向化IC > 0 ∧ 方向化IC ≥ 0.5·方向化探索期IC`；大组 `n ≥ 该维度有效组天数中位数`；反向显著 `方向化均值 < 0 ∧ z_HAC ≤ −2`。

## 10. 操作化默认（助手补拍，逐条待用户裁定）

方案未给数值/口径的，全部落在配置 `operationalizations[]` 并标 `assistant_default_awaiting_user_ruling`，不静默混进阈值：

| ID | 主题 | 操作化默认 |
|---|---|---|
| OP-1 | 样本量下限 | 各类有效样本 <60 → 证据不足（沿用本库 holdout_ic_check 的 n<60 约定，非新造数字） |
| OP-2 | HAC 口径 | Newey-West Bartlett 自动滞后，复用 `holdout._hac_se` |
| OP-3 | 参数失效定义 | 与子段有效性同一条规则（方案只写"预定的失效定义"未给数） |
| OP-4 | 有效分组/大组/反向显著 | 有效=天数 ≥30；大组=≥该维度中位数；反向显著=方向化均值<0 且 HAC z ≤ −2 |
| OP-5 | 2/3 的分母 | 行业与市值两维有效组**合池**计算 |
| OP-6 | 可复现容差 | 逐日 \|diff\| ≤ 1e-9；最终三态逐字一致 |
| OP-7 | FDR 全集完整性 | `universe_complete` 与 `includes_failures` 显式布尔，缺/false → 证据不足 |
| OP-8 | DSR 的 σ_SR | 真实 per-trial Sharpe 横截面（`trials_sharpe_series`）<5 有效读数 → 条件不足、不出 DSR 裁决（裁定②，v1.1.0/AMD-1）；候选 ICIR 横截面不得作替代；不套默认 0.5 硬判（沿 fullcheck E-11 inconclusive 语义） |
| OP-9 | 年化与 rf | √252 年化，rf=0 |

## 11. 已登记限制（不修判据，只登记）

| ID | 内容 |
|---|---|
| L-1 | 稳健类相对条软肋：探索期 IC 近 0 时 `≥0.5×` 形同虚设、只余 IC>0。按「终检期照此判定不得重新选比例」不静默修 |
| L-2 | 经济类与净收益 DSR 依赖扣费后组合收益链（订单/成交/成本模型），链未建成前真实活动这两类预期为证据不足 |
| L-3 | FDR/DSR 依赖跨会话完整台账，未闭合时多重检验类只能证据不足 |
| L-4 | holdout 当前仅逻辑掩码未物理隔离（批八待裁）；本双哈希门是协议层闸，物理隔离属数据层后续 |
| L-5 | 本阶段合成对照只证明判定器语义，不构成任何真实因子业绩证据 |

## 12. 方法出处

- FDR: Benjamini & Hochberg (1995), *Controlling the False Discovery Rate*, JRSS-B — https://onlinelibrary.wiley.com/doi/10.1111/j.2517-6161.1995.tb02031.x
- DSR: Bailey & López de Prado, *The Deflated Sharpe Ratio* — https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf

## 13. 验收判据（跑测前预注册；2026-10-16 执行结果随附）

| # | 判据 | 结果 |
|---|---|---|
| A1 | 合成阳性对照（六类证据齐且达标）→ 通过 | PASS ✓ |
| A2 | 合成阴性对照 → 失败（fail 压过证据不足，六类全 fail） | PASS ✓ |
| A3 | 稀疏对照（缺证据/样本不足/台账不完整）→ 证据不足，不得为通过 | PASS ✓ |
| A4 | 阳性前视对照 injected=True 而 detected=False → 前视类失败 → 总失败 | PASS ✓ |
| A5 | 篡改冻结阈值 / 未签定 / 活动被改 → `ProtocolGateError` 拒绝 | PASS ✓（含协议升版使旧活动失效） |
| A6 | evidence 携带的方向无法覆盖活动冻结方向 | PASS ✓ |
| A7 | BH 解析锚 `p=[0.001,0.01,0.03,0.04,0.5] → q=[0.005,0.025,0.05,0.05,0.5]` | PASS ✓ |
| A8 | HAC 退化锚：lag=0 时 se = 总体 std(ddof=0)/√n | PASS ✓ |
| A9 | 真协议已签定且校验一致 | PASS ✓ |
| — | 全套 | **37 passed / 0 failed** |

## 14. 修订规则

任何字段（公式、阈值、方向、选择规则、操作化默认）改动：协议 JSON 升版本（1.0.0 → 1.1.0）→ 重算哈希重签 → **所有旧活动作废重建**；已消耗/已查看区间登记不得删除，只能追加勘误。签字栏仅由本人填写，助手不代签。
