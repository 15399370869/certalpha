# 历史档案 · 股票—日期层与候选因子层双层隔离 v1

> 该协议于 2026-12-13 取消。下文保留原试验条件和当时的说明。生成、训练和签发命令均已停用，旧证书仅供只读复核。当前研究遵循[研究工作流](research_workflow.md)。独立终验、样本使用记录与时点校验继续生效。

## 1. 目的与边界

本实现把四类验证职责分开：

1. Purged Walk-Forward 是主部署模拟，只允许过去训练、未来验证；
2. 外折训练区内部使用 Purged K-Fold 选择参数、特征和预处理方案；
3. CPCV 生成多条组合式样本外路径，只作为稳健性分布，不替代主时间外结论；
4. sealed holdout 始终不进入开发切分，最终由既有 `certalpha.holdout.ensure_seal` 一次性消费守卫管理。

本层只能证明切分与候选信息流满足登记规则，不能单独证明原始数据是 Point-in-Time、实际训练代码确实在每折重新拟合预处理、因子有效或组合扣成本后盈利。

### 1.1 两种状态不得混用

| 状态 | 含义 | 是否可作为模型效果证据 |
|---|---|---|
| `MECHANISM_READY` | 协议、切分器、路径清单、哈希和失败关闭守卫已经建立 | 否 |
| `MODEL_ISOLATION_NOT_VALIDATED` | 尚无完整的逐折训练、选参、预测与 CPCV 路径指标证据 | 否 |
| `MODEL_ISOLATION_VALIDATED` | 独立核验脚本核对冻结切分、执行工件和选参记录 | 否；仅是登记运行的隔离执行证据 |

基础切分清单自身仍固定为 `MECHANISM_ONLY`，不能单凭它声称模型已经验证。2026-10-23 新增的独立晋级证书已经核对全部八项执行证据，因此登记的 Ridge 基线与候选试验可另行标记为 `MODEL_VALIDATED / MODEL_ISOLATION_VALIDATED`。该晋级只适用于证书绑定的代码、数据、协议和产物，不会反向把任意模型自动标成已验证。

## 2. 股票—日期层

所有证券在同一个交易日必须进入同一折，禁止随机打散股票行。本次 Ridge 执行协议的标签是 `close(t+5) / close(t) - 1`，样本信息区间按 `[t,t+5]` 登记。任何训练样本的信息区间与测试信息区间相交都会被 purge；测试信息区间之后再执行 5 个交易日 embargo。

主切分为四折 expanding Purged Walk-Forward。每个外折只使用测试段以前的日期。每个外折的训练日期内部再构造五折 Purged K-Fold，供超参数、特征和预处理方案选择。正式稳健性矩阵使用 `N=8、k=2` 的 CPCV，共 28 个组合、7 条组合路径。

holdout 边界前最后五个信号日的标签会消费 holdout 价格，因此这些日期被列入 `boundary_label_purged_dates`，不会进入任何开发切分。

## 3. 候选因子层

候选样本必须包含：

- `candidate_id`
- `campaign_id`
- `created_at`
- `feature_snapshot_at`
- `label_ready_at`
- `similarity_cluster`
- `parent_candidates`
- `outcome_class`（可选，但工程失败必须明确标注）

最后一个 campaign 作为验证 campaign，之前 campaign 才能进入训练候选池。训练标签必须在验证 campaign 开始前已经成熟；缺少标签或标签成熟过晚的候选记为 censored，不得当经济负样本。

同一 `similarity_cluster` 或存在父子关系的候选会形成一个无向连通分量。若该分量有成员进入验证 campaign，训练侧同分量成员全部 purge，避免同构公式、窗口近邻或修订父子链跨越训练和验证边界。

`ENGINEERING_INVALID` 与 `EVALUATION_CENSORED` 不进入经济模型训练集。

## 4. 产物

运行构建器后生成：

- `dual_isolation_manifest.json`：总清单及总指纹；
- `split_manifest.json`：外折、内折、CPCV 逐日清单；
- `candidate_isolation_manifest.json`：训练、验证、相似簇 purge、标签未成熟和工程失败名单；
- `evidence_status.json`：机制状态与模型验证状态的机器可读边界；
- `leakage_audit.json`：本次可证明的隔离断言；
- `holdout_access_log.json`：初始必须为 `sealed_unopened / access_count=0`。

每个 split 都带完整训练日、测试日、purged 日、embargo 日、测试信息区间和内容哈希。总清单能够用同一交易日历和候选账本确定性重建；任意字段修改都会导致校验失败。

## 5. 使用方法

仅建立股票—日期层：

```powershell
.venv\Scripts\python.exe scripts\build_dual_isolation_manifest.py `
  --holdout-start 2023-08-08
```

同时建立候选因子层：

```powershell
.venv\Scripts\python.exe scripts\build_dual_isolation_manifest.py `
  --holdout-start 2023-08-08 `
  --candidate-jsonl certalpha_runs\candidate_training_ledger.jsonl
```

确定性复核：

```powershell
.venv\Scripts\python.exe scripts\build_dual_isolation_manifest.py `
  --holdout-start 2023-08-08 `
  --candidate-jsonl certalpha_runs\candidate_training_ledger.jsonl `
  --check
```

候选账本缺字段时构建器会失败关闭；没有提供候选账本时，股票—日期层仍可生成，但候选层状态明确写为 `not_built_no_candidate_records`，不得声称双层验证已经完整执行。

## 6. 机制状态与执行证据不得混用

单独运行切分构建器时，只能得到 `MECHANISM_READY / MODEL_ISOLATION_NOT_VALIDATED`。此时仍须由模型执行器逐折落盘 `preprocessing_fit_manifest.json`、内层选择结果、外折预测、CPCV 训练内选择结果、28 个组合预测和 7 条路径指标；再由独立核验器回读日期、哈希和选参结果，才可生成晋级证书。

2026-10-23 的 Ridge v2 已完成上述执行并通过八项证据核验，因此只有该证书绑定的代码、数据、协议和产物可标为 `MODEL_ISOLATION_VALIDATED`。基础机制清单本身仍保持 `MECHANISM_ONLY`，其他模型不会自动继承 v2 状态。

未持有有效晋级证书时，允许使用的准确表述是：

> 双层隔离机制、冻结切分清单和失败关闭守卫已经建立并通过构建测试；模型尚未完成隔离验证，当前产物不得作为活动模型效果证据。

以下表述在状态晋级前均被禁止：“模型已经通过双层隔离验证”“D2 已通过 Purged Walk-Forward”“模型已通过 CPCV”“七条路径均稳定”“sealed holdout 已证明模型有效”。即使 v2 已获得隔离晋级证书，也仍禁止将隔离通过写成“模型有效”“组合盈利”或“holdout 已通过”。

## 7. 2026-10-23 执行结果与严格边界

当前已经形成两类分层执行证书和一张汇总证书。这里的“独立核验”指另一个脚本回读工件，并非外部第三方审计，也不是从原始数据重训并独立复算全部指标：

- `stock_date_model_isolation_certificate.json`：核验 4 个外折、100 次外层训练内参数评价、168 个 CPCV 训练内折、840 次 CPCV 训练内参数评价、28 个 CPCV 组合、7 条路径和 32 份逐股票预测；
- `candidate_model_isolation_certificate.json`：核验候选创建时间、标签成熟时间、父子/相似簇 purge、训练侧预处理和验证候选预测；
- `model_isolation_validation_certificate.json`：独立回读前两张证书、原始产物与哈希后，对八项证据作最终晋级。

最终隔离状态为 `MODEL_ISOLATION_VALIDATED`，但效果状态仍为 `NOT_ESTABLISHED`。原因是候选模型只有 10 个隔离训练候选和 10 个验证候选，验证相关性为 `-0.302`、RMSE 为 `0.0416`；它证明流水线没有把验证候选及其父特征泄漏给训练侧，却没有证明候选质量预测有效。

Ridge v2 基线的四个 Walk-Forward 外折 RankIC 分别约为 `0.0959 / 0.0801 / 0.0824 / 0.1164`；28 个 CPCV 划分均值范围约为 `0.0720–0.1234`，七条 CPCV 路径平均 RankIC 约为 `0.0934–0.0961`。每个 CPCV 划分都只使用其自身六个训练时间组完成 alpha 选择，最终 8 个划分选择 10，20 个划分选择 100。

最初的 `ridge_v1_20261023` 调试运行曾用外折选择结果汇总 CPCV alpha；该规则不能保证对每个 CPCV 测试组合严格训练内选参，故已经撤回并在原目录写入 `WITHDRAWN.json`，不得引用其证书或数字。上述 v2 数字仅属于 CSMAR 开发区间、当前 30 特征、当前 Ridge v1.1 协议和未扣成本的预测层观察。sealed holdout 仍为 `access_count=0`，不得把这些数字称为最终独立样本外收益或可交易结论。
