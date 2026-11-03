# 数据与组合执行工程加固（2026-11-02）

本轮交付范围：上传来源登记、实际面板质量检查、公司行动重复与未知值处理、开发区回放的源码冻结。不是全项目工程认证，也没有解除历史版本、全市场覆盖或独立收益验收限制。

## 1. 来源登记

`scripts/register_csmar_uploads.py` 对10份上传包重新计算实际ZIP SHA256，回读其字段说明并与已完成的核验档案匹配。输出新目录，拒绝覆盖已有目录。来源、字段说明及前次扫描范围共同登记，状态固定为 `PROFILED_UNADMITTED`，`formal_use_allowed=false`。

真实登记：`certalpha_runs/engineering_data_20261102/source_registration_v1/registry.json`。资产负债表仍仅作schema级核对，未冒充全行验收。注册表记录前次profile摘要，其统计数字继承已绑定源文件的扫描结果；不是再次独立全表重算。下载目录里的原始ZIP仍是绑定来源，移走或修改后应重新登记，不能只凭旧路径使用。

## 2. 面板检查接入执行入口

新增 `certalpha/execution_data_quality.py`，直接检查实际输入，不信任页面或调用方填入的PASS字段：

- 日期有效、日频、唯一、有序；字段/股票列唯一；关键状态与价格列对齐。
- 每个请求股票-日期的成员资格可判定；成员的上市、退市、停牌、ST状态不可未知；上市与退市不能同时为真。
- 对成员中已上市、未退市、未停牌的单元，OHLC及复权因子须有限且大于零，OHLC上下界自洽；量额有限且非负。
- 输出错误数量和最多10个定位样例、成员单元分母、实际面板内容哈希。

严格开盘执行或要求日期结算的协议调用 `require_execution_panel`，问题直接拒绝。旧日线诊断仍可保留保守代理结果，但报告会显示检查问题；不能凭计算成功宣传正式可交易收益。检查结果进入返回报告和执行输入哈希。

`OBSERVED_CELLS_PASS`只表示传入单元满足这些机械检查；不能证明传入股票集合和交易日历完整，也不能证明字段当时可得。结果固定保留 `full_market_coverage_proven=false`、`historical_publication_proven=false`，原股票池、开盘观测、结算与证据门禁仍需分别通过。

## 3. 公司行动诊断修复

`pit_data.get_corporate_actions` 已接入 `corporate_action_quality.prepare_diagnostic_events`：完全相同记录先去重；同一业务键的冲突版本拒绝；同股同除权日多方案在未证明权益基数前拒绝自动求和/连乘；现金权益两列均缺失、负值、非有限值及非数字拒绝。

旧诊断口径保留税后优先/税前退回，并将缺失送转腿按零计算的次数显式登记为诊断假设，继续 `strict_settlement_ready=false`。严格结算已有 `csmar_settlement` 字典绑定及明确现金口径，不能直接使用诊断结果替代。未来需把缺失腿逐事件补成有来源的明确零或正值。

## 4. 真实回放与证据

`scripts/portfolio_execution_smoke.py` 在运行前冻结整个certalpha Python源码清单、脚本和评价协议文件的实际摘要，运行后重新核对清单与内容；变化则拒绝证据。输出拒绝覆盖已有文件。新增模块也纳入绑定。

本轮在既有开发区沪深300、2022-01-04至2022-04-29、固定20日动量、Top20和既定成本情景下回放。`real_execution_smoke.json`、`real_execution_smoke_final.json`、`real_execution_smoke_final_v2.json` 保留为阶段记录；当前交付定位见 `delivery_receipt_v4.json`。收益读数仅是该示例的开发回放，不是新因子或前向盈利证据。

阶段回放发现复权算术会在本应相等的价格之间产生极小浮点差异。OHLC检查现采用 `8 × float64 epsilon × 最大绝对OHLC` 的舍入容差，并加入正向与反例测试。阶段文件中的68个OHLC范围告警不再作为已确认价格质量问题；仍需保留阶段文件，不能静默覆盖旧结果。未知ST状态仍是独立的数据阻断条件。

v2实际结果：77个交易日、300只股票、23,100个传入成员单元，仍有19个 `unknown_is_st`，无OHLC范围告警，质量判定为 `BLOCKED`。例如600030在2022-01-19至01-26部分交易日、601108在2022-03-31起部分交易日状态未知。该分母来自传入面板，不是独立证明的完整历史指数成员分母。

公司行动中本窗口未发现完全重复行，但 `Perspt` 和 `Pertran` 各10个缺失，共20个送转字段缺失仍按旧诊断零值假设留痕，`strict_settlement_ready=false`。这不是20笔已确认无送转事件。

旧日线代理执行返回 `COMPUTED`，示例毛收益-22.1221%、净收益-23.543916%；同时实际数据质量为 `BLOCKED`，不具备正式执行准入。严格开盘或日期结算入口会拒绝上述未知状态，已由生产入口反例测试覆盖。此次实际运行并非严格开盘模式成功。

v2回放绑定213项源码/协议文件，产物SHA256为 `d32121a633bf75229e8d3dfa6842aba24b9e3236aec89d14ed42daedb0c8a7e6`。回放后 `certalpha/index_backtest.py` 发生变化，交付复核拒绝将v2视为当前源码的证据。v3回放期间源码再次发生变化，运行以exit code 1拒绝生成成功产物，留痕见 `rejected_replay_v3.json`。随后以新文件名v4重新运行。旧 `delivery_receipt.json` 为阶段收据，其源码匹配结论仅适用于当时版本；最终状态以v4收据为准，不回写旧摘要。

## 5. 验证

v4回放完成，产物SHA256：`f83bd05ed32dd632d80047625feb669fdd7be523c77e219f80583e71dce61700`。数据质量、公司行动缺失和上述收益读数与v2一致；源码清单在该次运行前后未变。交付时再次计算源码哈希，核对结果存入v4收据。这是指定窗口的工程验证，正式数据准入仍未通过。

相关8个测试文件77项通过（最终复验7.56秒），覆盖数据未知/伪造PASS/非有限价格/负成交量/OHLC矛盾与机器舍入、生产日期结算入口、重复分红/冲突版本/未知现金、严格结算、非整股及已有冻结漂移规则。未宣称全仓回归已完成。

复验命令：

```powershell
.venv\Scripts\python.exe -m pytest tests/test_execution_data_quality.py tests/test_portfolio_execution_layer.py tests/test_corporate_action_policy_registry.py tests/test_portfolio_readiness_drift.py tests/test_backtest_repair_20261029.py tests/test_csmar_strict_settlement.py tests/test_fractional_simulation.py tests/test_line_c_verified_bundle.py -q --tb=short
```

## 6. 尚未关闭的条件

1. 固定预期股票-日期分母并对齐来源筛选条件，证明不是静态当前股票池或遗漏交易日。
2. 补完整ST历史、重新上市/恢复上市状态，明确来源里的未知T状态。
3. 解释限价缺失与不设限规则，补目标窗口所需的完整新行情；两列代码/日期导出不能替代价格。
4. 补逐证券资本变更与完整公司行动，核对分红方案版本、现金可用及新增股可卖时间。
5. 独立前向收益与全链无前视仍需按冻结协议评价。

任何绑定了旧源码清单的确证合同都会检测到本轮代码变化。需为新版本重新登记，不回写旧合同的哈希、不覆盖旧结果，也不能把已查看的窗口重新称为独立封存集。
