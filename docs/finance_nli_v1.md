# 金融文本蕴含与确定性任务漂移门禁 v1

## 1. 判定架构

本模块采用三道相互独立的证据：

```text
PDF 精确页级引文
        ↓
金融 NLI / Cross-Encoder 五分类概率
        ↓
确定性金融任务漂移规则（独立重算，可覆盖模型）
        ↓
人工核对原文、语境和推导关系
        ↓
最终知识合同与确证轨门禁
```

模型不是最终裁判。即使模型输出 `ENTAILED=0.99`，只要规则发现论文是时间序列信号而实现使用横截面 `rank()`，最终结果仍为 `TASK_DRIFT`。只有最终标签为 `ENTAILED`、页级引文准确、规则无阻断且人工复核账本存在批准事件时，论文 claim 才能通过。

## 2. 五类模型标签

| 标签 | 含义 | 能否作为论文支持通过 |
|---|---|---|
| `ENTAILED` | 原文直接支持当前主张，且未检测到工程漂移 | 还需规则与人工复核通过 |
| `PARTIALLY_ENTAILED` | 原文只支持主张的一部分，或实现包含已声明适配 | 否，应拆分 claim 或改为工程适配 |
| `CONTRADICTED` | 原文明确与主张冲突 | 否 |
| `UNSUPPORTED` | 原文没有足够信息支持该主张 | 否 |
| `TASK_DRIFT` | 论文任务与当前实现的资产、目标、方法或评价任务不同 | 否 |

模型输出必须包含五类完整概率，概率和为 1；`label` 必须等于概率最大项。输出还必须绑定：

- `model_id`；
- 模型工件 SHA256；
- 原文片段 SHA256；
- 待判定主张 SHA256。

原文或主张修改后，旧模型输出自动失效。

正式人工复核和确证 worker 不只检查模型哈希，还会从绑定的本地模型工件重新推理，并逐项比较标签、五类概率及文本哈希。合同中手工伪造或修改的模型概率不能通过。

## 3. 确定性规则

规则引擎位于 `certalpha/finance_nli.py`，不调用语言模型。当前覆盖：

| 规则 | 触发条件 | 判定 |
|---|---|---|
| `R01_TSMOM_TO_CROSS_SECTION` | 论文为时间序列动量，实现为横截面或出现 `rank()` | `TASK_DRIFT` |
| `R02_CROSS_SECTION_TO_TIME_SERIES` | 论文为横截面，实现改成时间序列 | `TASK_DRIFT` |
| `R03_ASSET_CLASS` | 股票、期货、债券、外汇等资产类别不一致 | `TASK_DRIFT` |
| `R04_PREDICTION_TARGET` | 收益预测被改为风险预测，或反向改写 | `TASK_DRIFT` |
| `R05_METHOD_FAMILY` | 神经网络、树模型、线性公式等方法族不一致 | `TASK_DRIFT` |
| `R06_OBJECTIVE` | IC、Sharpe、MSE、分类目标不一致 | `TASK_DRIFT` |
| `R07_RETURN_DEFINITION` | 原始、风险调整、超额或对数收益定义不一致 | `TASK_DRIFT` |
| `R08_REQUIRED_COMPONENT_MISSING` | 论文要求 MACD 等组件，表达式和组件清单均没有 | `TASK_DRIFT` |
| `R09_MULTI_TO_SINGLE_SCALE` | 多尺度模型被压缩成单窗口 | `TASK_DRIFT` |
| `R10_TEMPORAL_SCALE_MISMATCH` | 实现窗口不属于论文使用的尺度 | `TASK_DRIFT` |
| `R11_DIRECTION_CONTRADICTION` | 论文方向与实现方向相反 | `CONTRADICTED` |
| `R12_CORRELATION_TO_CAUSALITY` | 相关性结果被写成因果机制 | `UNSUPPORTED` |
| `R13_ENGINEERING_ADAPTATION` | 实现声明了论文原文没有的工程适配 | `PARTIALLY_ENTAILED` |
| `R14_NEURAL_TRAINING_MISSING` | 论文要求训练神经网络，但实现登记为未训练 | `TASK_DRIFT` |
| `R15_SHARPE_TRAINING_MISSING` | 论文要求 Sharpe 损失，但实现未训练或损失不是 Sharpe | `TASK_DRIFT` |

规则采用保守优先级：

```text
TASK_DRIFT > CONTRADICTED > UNSUPPORTED > PARTIALLY_ENTAILED > ENTAILED
```

模型只能使最终判定更保守，不能压过更严重的规则结果。

论文必需组件以表达式 AST 中真实出现的字段和算子为准，`implementation_spec.components` 只作说明，不能靠手工写入 `macd` 绕过缺失检查。训练类实现必须明确登记 `training_performed` 和 `training_loss`。

## 4. 训练数据合同

训练数据为 JSONL，每条至少包含：

```json
{
  "example_id": "hn_tsmom_001",
  "premise": "论文原文或经授权标注的前提",
  "hypothesis": "待判定主张",
  "label": "TASK_DRIFT",
  "hard_negative_family": "tsmom_vs_cross_sectional_momentum",
  "source_type": "human_annotated|synthetic_minimal_pair",
  "notes": "标注理由"
}
```

八类困难负样本均为强制覆盖项：

1. TSMOM 与横截面动量；
2. 股票与期货；
3. 收益预测与风险预测；
4. 单尺度与多尺度；
5. IC 优化与 Sharpe 优化；
6. 原始收益与风险调整收益；
7. 相关性与因果机制；
8. 论文结论与工程适配。

种子数据位于 `data/finance_nli/hard_negative_seed_v1.jsonl`。它只用于模式定义、单元测试和标注培训，数量不足以证明模型质量，禁止把种子集上的表现写成生产效果。

验证命令：

```powershell
.venv\Scripts\python.exe scripts\finance_nli.py validate-data `
  --input data\finance_nli\hard_negative_seed_v1.jsonl
```

## 5. 模型训练与推理

仓库提供一个可训练、可哈希的 sklearn TF-IDF + Logistic Regression 基线，用于建立端到端接口和低成本基准。默认训练门槛为：

- 五类标签每类至少 20 条；
- 八类困难负样本每类至少 5 条；
- 所有样本必须有唯一 ID 和来源类型。

训练：

```powershell
.venv\Scripts\python.exe scripts\finance_nli.py train-baseline `
  --input <人工标注训练集.jsonl> `
  --out certalpha_runs\finance_nli\baseline_v1
```

输出包含 `model.joblib` 和 `manifest.json`，后者登记数据集哈希、类别数量、困难负样本覆盖、软件版本及模型工件哈希。推理前重新校验模型哈希，工件被修改后拒绝加载。

本模块还支持本地 Hugging Face sequence-classification Cross-Encoder。只允许 `local_files_only=True` 加载，不会运行时下载未知权重。Cross-Encoder 目录必须有登记五类标签和模型 SHA256 的 manifest。PyTorch/Transformers 不属于主工程默认依赖，部署时必须单独锁定版本并纳入运行指纹。

## 6. 对话工具接入

论文工作流顺序为：

1. `search_papers`；
2. `download_paper_pdf`；
3. `locate_paper_quotes`；
4. `assess_financial_entailment`；
5. 人工复核；
6. 生成带 `financial_nli` 的知识合同；
7. 进入预筛或确证申请。

配置本地模型：

```powershell
$env:CERTALPHA_FINANCE_NLI_MODEL="D:\models\certalpha_finance_nli_v1"
$env:CERTALPHA_FINANCE_NLI_BACKEND="sklearn"
```

Cross-Encoder 使用：

```powershell
$env:CERTALPHA_FINANCE_NLI_BACKEND="cross-encoder"
```

未配置本地模型时，工具明确返回“金融 NLI 未执行”，论文 claim 不得标记为 `ENTAILED`。系统不会用普通对话模型临时猜一个分类结果。

## 7. 训练与评价要求

正式模型不能用训练集准确率作为证据。至少需要：

- 论文级分组切分，同一论文片段及其改写不得跨训练/测试；
- 困难负样本族分层结果；
- 五分类混淆矩阵；
- `TASK_DRIFT` 召回率和假阴性率；
- `ENTAILED` 精确率，重点控制错误放行；
- 概率校准误差；
- 中文、英文和中英混合材料分层；
- 不同行业、资产类别、论文年份的外部分层；
- 模型、规则、模型+规则、模型+规则+人工四组消融；
- 独立人工双标及分歧仲裁。

只有独立测试集上的结果才能作为模型效果证据。当前代码完成了训练接口、工件哈希、规则引擎、工具接入和门禁；仓库内种子集不构成模型准确率证据。

独立测试集评价命令：

```powershell
.venv\Scripts\python.exe scripts\finance_nli.py evaluate `
  --backend sklearn `
  --model certalpha_runs\finance_nli\baseline_v1 `
  --input <从未参与训练的论文分组测试集.jsonl>
```

输出包括五分类混淆矩阵、逐类 precision/recall/F1、macro-F1、`ENTAILED` 精确率、`TASK_DRIFT` 召回率与假阴性率。测试记录缺少 `paper_group_id` 时会明确警告不能证明论文级防泄漏。

## 8. 信任边界

- 模型可能把词汇相似误判为蕴含，因此不能单独决定通过；
- 确定性规则只覆盖已结构化的任务差异，不能发现所有隐含语义漂移；
- `paper_scope` 与 `implementation_spec` 的人工标注错误仍可能影响规则；
- sklearn `joblib` 工件只能来自受信任的本地训练流程；哈希保证未被替换，不会把不可信 pickle 变成安全文件；
- 人工复核必须查看完整段落和上下文，不能只看模型标签；
- NLI 通过只证明指定原文支持指定主张，不证明论文可复现、因子在 A 股有效或扣成本后有收益。

