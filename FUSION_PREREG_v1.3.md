# 融合阶段预注册 v1.3（R-R21 确定性换代，2026-09-26）

状态: **已冻结**（本文件 SHA 先于任何 bitwise 实验入册——R-R21 §3.1：禁止看到哪组参数能过再反向选择）。
前置版本: `FUSION_PREREG_v1.2.md`（SHA256 `7c40d2776a4fca0397ed5bc08858c9d5d1c09ca86bff264c3cc3d8dd369d6d3f`，原样保留，不覆盖）。
协议 diff: `task5_data/fusion/FUSION_PREREG_v1.2_to_v1.3.diff.md`。
修订动因: R20 审计——A8-4 replay fold1 因 LightGBM `num_threads=0`（宿主默认线程语义）发生数值位移并翻转胜出臂（0.34297 row → 0.3557 daynorm）；机制可定位≠预注册接受规则。本版把"固定环境可稳定重放"（R20 计划硬门⑧）从口号落成可验收的冻结参数与判据。
**v1.3 只处理确定性和审计漏洞，不调整任何性能相关参数。**

---

## §6 确定性合同（本版新增，适用于所有 development/replay 批的学习器训练）

### §6.1 LightGBM（分支 lgbm / lgbmr / lgbmc(即 binary 腿) / lgbmx）
```
num_threads           = 1
deterministic         = True
force_col_wise        = True
seed                  = 42
feature_fraction_seed = 42
bagging_seed          = 42
data_random_seed      = 42
```
- 选 `num_threads=1`：当前目标优先可复现而非训练速度；`force_col_wise=True` 同钉，消除自动 row/col 路径选择带来的宿主差异。
- 其余数值超参（learning_rate=0.05, num_leaves=63, min_data_in_leaf=2000, feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, num_boost_round=400）与 v1.2 完全一致，**不得改动**。
- `extra_seed` 不显式设置：LightGBM 语义为缺省回退 `seed`；parameter_contract 记录该回退声明。

### §6.2 CatBoost（分支 cat_R / cat_RA / catr_R / catr_RA；cat=RMSE Regressor，catr=YetiRank Ranker）
```
thread_count          = 1
random_seed           = 42
allow_writing_files   = False
```
- 未显式设置的**随机相关项**全部显式声明为库默认并逐版核对（不依赖隐式行为）：`bootstrap_type=Bayesian`（默认；未启用采样时无随机消耗）、`subsample`、`sampling_frequency`、`rsm`——Bayesian bootstrap 若被未来分支激活必须先进本版评审。
- 其余数值超参（iterations=400, depth=6, l2_leaf_reg=5.0, learning_rate=0.05）与 v1.2 一致，**不得改动**。
- `allow_writing_files=False`：杜绝 catboost_info 落盘扰动工作区（preflight v2 第⑨项的门禁对象）。

### §6.3 Ridge（ridge_R / ridge_RA）
手写分块 float64 正规方程（`ridge_fit_predict`，等价 sklearn cholesky+sample_weight）——无迭代随机性；BLAS 归约顺序受线程数影响，因此**同样受 §6.4 线程合同约束**。SEED=42 / RIDGE_ALPHA=10.0 不变。

### §6.4 线程环境合同（本机与云统一）
```
OMP_NUM_THREADS=1  OPENBLAS_NUM_THREADS=1  MKL_NUM_THREADS=1  NUMEXPR_NUM_THREADS=1
```
四值写入 `environment.json` 的 `threads_env`（既有字段，本版起为**硬门**：任一≠"1" 即环境不合格）并纳入 `parameter_contract.json` 的 canonical 哈希域。训练进程内以 `os.environ` 先行设置（早于任何数值库 import 的路径由 harness 强制）。

### §6.5 作用域
- 本合同约束 **nested/inner 链**（`scripts/task5_ml.py`）与确定性 harness。
- `scripts/task5_final.py`（final 管线，封存）与 `scripts/task5_weight_ab.py`（ANALYSIS_ONLY 诊断线）**不在本版改动范围**：final 未解封（R-R21 权限矩阵），诊断线不进正式；若未来解封须先入本合同评审。

## §7 确定性验收判据（bitwise，先于实验冻结）

### §7.1 运行形态
≥3 次**独立进程**运行（run1/run2/run3；预注册最低门 = 任意 2 次全等）。同一输入 manifest、同一 parameter contract、同一代码 content-tree。

### §7.2 必须 bitwise 一致的对象（逐模型）
1. 输入 manifest SHA（`input_manifest.json` 自哈希）；
2. 模型参数 canonical JSON SHA（`parameter_contract.json` 规范化序列化）；
3. 预测数组 dtype、shape；
4. 预测数组规范化二进制 SHA（float64 C-order 裸字节 sha256）；
5. prediction parquet SHA（生产写出通道同格式）；
6. inner score canonical JSON SHA（逐 inner subfold 的官方口径分，canonical JSON）；
7. representative winner（§2.3 六级平分后实名）；
8. row/daynorm weight-arm winner；
9. C01–C12 winner（§2.4 四級平分后实名）；
10. frozen recipe SHA（以上全部冻结后的配方 canonical JSON 自哈希）。

### §7.3 模型二进制文件处置
预测字节完全一致=硬门；CatBoost `save_model` canonical dump / LightGBM `booster.dump_model()` canonical JSON 的哈希=硬门；**原始模型文件哈希（.cbm/.bin）只作披露**——若原始文件仅因非语义元数据（时间戳等）不同，不得据此放宽 §7.2 任何一项。

### §7.4 失败处置
任一对 (§7.2 任一对象) 在 ≥2 次运行间不一致 → `DETERMINISM-BITWISE-FAIL`：
不调容差、不启动第 5 批、查明模型/序列化/数据加载/线程来源、修复产生新代码 SHA、重冻结对应 prereg diff、重新完整跑确定性验收。

### §7.5 rep 实验边界（= R-R21 §3.3，不消费 A8 的法律定义）
允许：完全合成单调数据；生产同构合成面；已有 outer-train 内 I1–I3 scope；已封存输入 manifest；Ridge/CatBoost/LightGBM 完整代表候选。
**禁止进入实验进程**：outer validation 标签、outer_result.json、pooled OOF report、final-val 标签、holdout 标签、历史 outer winner 分数作为参数选择依据。
判据（自证）：harness 以 `CERTALPHA_LABEL_SCOPE_END` + `sys.addaudithook` 断言越界标签文件零打开、零官方 outer scorer 调用；产物目录不出现 outer 命名空间。
rep 只回答"相同输入能否得到相同输出"，不回答"性能是否更高"。

### §7.6 产物目录（写入即披露，全件带 SHA）
```
task5_data/fusion/determinism_v13/
  prereg_sha.json  parameter_contract.json  environment_contract.json  input_manifest.json
  run{1,2,3}/{environment.json, predictions_manifest.json, selection_result.json}
  bitwise_comparison.json  DETERMINISM_VERDICT.json
```
bitwise_comparison 用 schema `determinism-comparison-v1`（runs / input_manifest_sha256 / parameter_contract_sha256 / models{*}.prediction_shas+bitwise_equal / representative_selection_equal / weight_arm_selection_equal / recipe_sha_equal / verdict）。

## §8 批次键换代声明（如实）
`task5_ml.py` 在 `protocol_manifest.code` 域内：§6 参数落地**必然**产生新 batch_hash——这正是"确定性换代=新协议"的预注册表达（R20 计划硬门⑧）。第 5 批（若获授权）将以新锚运行；e715258b448f 与 c6740b32011b 两批历史工件**不回写、不重释**，其判词（R20 冻结）维持。prereg SHA 的绑定通道：preflight v2 第①项 + launch_receipt（v7 已含 preflight_report_sha256/freeze_commit 字段）。

## §9 对下游门的承诺（R20-4～R20-6 绑定本文件）
- R20-4 inner manifest validator v3：强制生产参数==本合同 §6（乱序日历/改 mine_fraction/min_fit_days/自哈希重签非冻结 manifest 一律拒）；完成标志 `INNER-MANIFEST-V3-READY`。
- R20-5 formal production inner adapter：frozen recipe 绑定 §2.1/§2.2 全链+§6 参数合同；完成标志 `FORMAL-INNER-FREEZE-READY`。
- R20-6 preflight v2：readiness 与 authorization **分离呈报**——无第 5 批授权时输出 `FORMAL-CODE-READY / DETERMINISM-LOCAL-PASS / A8-EXTENSION-NOT-AUTHORIZED / CLOUD-LAUNCH-BLOCKED`，不折叠为单一 PASS/FAIL。

## 明确不变清单（本版未触碰，承 v1.2）
- fold-equal 主口径与 pooled 并列纪律（RULING-1）；λ 语义与网格（RULING-2）；Ridge/CatBoost 枚举与代表选择/六级平分（RULING-3）；C01–C12 参数表；§2.1 三条件数值（0.80/0.70/200）与 §2.2 阈值（0.003/−0.005/覆盖率下限）；A8=4 已消费现状与第五批硬阻断（RULING-4/R20/R-R21）；§7(replay 验收)只认证据原则；final/holdout 继续封存；旧批 corrected 0.36829=PROVISIONAL DEVELOPMENT OOF 与 A8-4=NUMERICAL_REPLAY_DIVERGED(FOLD1) 判词。

## 生效条款
- 本文件冻结 SHA 入册 `task5_data/fusion/STATE.json`（`prereg_v13_sha256`）；正式融合模块与 preflight v2 开工判据 = 实现内登记 SHA == 本文件 SHA256；
- §6/§7 冻结**先于**任何 bitwise 运行；bitwise 结果只能给 PASS/FAIL，不能反向改参数（改参数=新 prereg diff）；
- 本文件不批准任何云运行：第 5 批仍需不可变审查包+单独前瞻授权（R-R21）。
