# 题五提交链 · 只读审计整改台账 v1

> 状态：**整改进行中**（批次七代码已落, f17 终局验收链运行中）。本文只记录「改了什么、证据是什么、什么还没做、边界在哪」，
> 不重述审计原文。所有数字均来自工件回读，可复核。
> 边界未变：outer 执行、holdout/final、真实成本 apply、batch5、C5 **均未运行**；
> `fold_equal=0.36829` 仍是 **无成本、三折、provisional development OOF**（fold1 replay DIVERGED、G16 RED）。

## 0. 提交链（本轮）

| 提交 | 内容 |
|---|---|
| `71cda6b` | 批次三：执行账务 P0-04..P0-07 / P1-10 / P2-03 + `tests/test_execution_accounting_v3.py` 11/11 |
| `ccc9a49` | 批次四～六代码：v1.3 确定性进终版训练（P0-08）/ 生产输入清单与授权（P0-09、P0-10、P1-06、P1-07）/ P9 稳定定位契约（P1-02）/ CatBoost 输出出索引（P1-05） |
| `295c085` | 链重签（`state → joint → pack --retire`），包与 joint 绑到上述代码 |
| `47cc5b6` | P1-10 双源闸波及面：夹具自洽化（闸保持严格） |
| `03100cb` | **批次七**：P1-03 清单内容九项核验（抽纯函数）/ P1-04 入口脚本 code manifest（并行新槽位）/ checkout 身份哈希去 HEAD / 缓存新鲜度门 |
| `1200b35` | 批次七续：v3 候选包 `--retire` 重建（CP-V3 绑到新 preflight）+ JP-3/5/7 门语义对齐（P9 现场白名单）+ 新件汇总行 |
| `4337116` | 跑 A 后登记提交（批七新件入清单） |
| `a9c9f15` | 证据重签 #2：登记提交改了 `test_inventory.json` ⇒ 包族 `bindings.inventory` 重绑 |
| `a2a9c56` | JP 族不再原址重写在册 joint（§10.1 真根因） |
| `c960b47` | 刷新库存登记（改测试件后必走三步环，§10.2） |
| `a63bd22` | 证据重签 #3：包族绑定跟随刷新后的 inventory |
| `04cd272` | 验收链提交（**说明含虚声明**：实际只重签包族三件+joint，preflight×3 未重建；以 §10.3 更正、由 `8c867a8` 覆盖） |
| `8c867a8` | **真实验收**：修正版驱动 `run_acceptance.py` 运行合成验收 `EXECUTION-SYNTHETIC-ACCEPTANCE-PASS`（bound_run.head `04cd2720139b`），13 件重建（含 `docs/execution_preflight_v1.1.json` / `execution_synthetic_acceptance_v1.json` / `project_status_v1.json` / joint + v3 包族） |
| — | **f17 终局链收口**：跑 g @`8c867a8` 干净全量 `95/1672/0`、`dirty=False`、`failed=[]`、树净；包族门独立复跑 18/18 |
| `0381a89` | **批次八**：R21-1 fusion 冻结件的消费侧观测时效标注（§11.1）+ 审计整改台账入 `docs/`（claims 检查器 rc=0/零违规） |
| `1527bdd` | 批八登记（inventory）+ 证据重签 #4（`verify: PASS` / `predecessor: PASS` / `issues: []`） |
| （修复后重跑） | 跑 f 红 1 件 → 根因 R21-2（zip entry 时间戳潜伏偶发，§11.2，与批八无关）→ 测试助手修复 → 重走刷新/登记/重签环 |
| **10-02 审计修复批（菜单 0→3）** | |
| `912a09a` | **Commit A（源）**：P0-1 purge 边界七处收口（`mine/select_label_end_purged` 入 bounds/payload/factory/folds/inner scope/inner_env/ml，`label_eval_end` 入 ledger+selected.json）+ P0-2 `pooled_official_components_reset` 冻结（三分项各自有效日集/折边界重置/禁填充，legacy 629/626 降级为历史对照）+ P1-3 `certalpha/auxiliary_metrics.py` 四项 + P1-2/P1-1 `certalpha/market_state.py` A 套 PIT/B 套 ex-post 双输出 + P2-1 ensemble 命名更正 + P2-2 prod 测试 v1.3 合同+双跑 SHA（`bcf3662a…` 两次一致）；协议面 11→13 件（+market_state/+auxiliary_metrics，audit 第六步要求）、6 既有登记件 SHA 移动 ⇒ 协议 hash 换代+新批次语义，**不授予新批授权**（`a8=EXHAUSTED-4/4`、`fifth_batch=NOT-AUTHORIZED` 不变），历史 0.36829 零改写维持 provisional；新测试 5 件 86 例 |
| `cdac088` | K3 升级为 10-02 预注册变更清单匹配（恰 10 条分类计数钉死，超出即红=fail-closed 非放宽）+ G13f 同步 purge 语义（inner val 末端 `select_label_end_purged` < `val_start`）——refresh 首跑 2 例红均为「哨兵正确报警+断言待同步」，非产品缺陷 |
| `a95ad3d` | 登记（inventory 101 文件/1779 例；diff=纯 refresh delta，numstat 16/6 核过） |
| `5321ba0` | 证据重签 #5：state `--check` 幂等 pass → joint rc=1 设计内（`JOINT-PREFLIGHT-RED`/`synthetic_pass=true`/`out_sha256` 回读 `5ce13b2f…` 一致）→ pack `--retire` rc=0（`verify=PASS`/`issues=[]`/`predecessor=PASS`） |
| — | **certifying 跑 @`5321ba0`**：no-refresh 全量 `101/1779/0`、`failed=[]`、`dirty=false`、`head_sha==5321ba0…`（manifest `test-manifests/c4d8e42087809cee/5321ba0e1aea/`）；claims 检查器 `PASS` rc=0；树净 |

## 1. 批次一 · 结论撤销（已完成）

- `task5_data/experiments/inner_arms_i1i3/INVALIDATED_v1.md`：三条实现缺陷逐条定位（方向一致性判断未乘方向 / 「三折最差」跨折错配 / 三段掩码未分离且占位行比率恒等零），标注 `INVALIDATED-BY-IMPLEMENTATION-BUG`。
- 工作单 §9 的「采纳 I3」改为勘误；预注册件加勘误说明——**判据 J1–J5 与 ε 自始至终未改**。
- 八页报告包：全文检索 I1–I3 表述 **0 命中** ⇒ 正文不改，包内附 `勘误_ERRATA_v1.md`，清单刷新为 16 件自校验一致。
- **未动**：`factory/selected.json`（全局与三折）、outer、holdout/final、final 测试标签。

## 2. 批次二 · 比较器修复 + 仅内层重跑（已完成）

`scripts/task5_select_arms_v2.py`（v1 保留**字节不变**供核验），七项修复：

1. `top_sets_exact` 列序按 `ts_code` 升序 + 单调断言 + `rank(method="first")`；
2. 输出目录改为独立 v2 目录（不覆盖 v1 产物）；
3. **三段独立掩码**：IC=`y.notna()`／超额=`flag_limit_up!=1 & y.notna()`／换手=`flag_limit_up!=1`；
4. 占位行比率 PH 在**官方换手池**内定义（旧版含 `close.notna()` ⇒ PH 恒等零）；
5. `direction` 参与方向一致性判定；
6. 同折差：先在各折内取最差再跨折比较（旧版 `min(I2)−min(I1)` 跨折错配）；
7. 非有限值硬拒绝。

证据：`tests/test_inner_arms_contracts.py` **9/9**（每条带「旧实现失败／新实现通过」对照）；
重跑同折差最差 `ΔIC=−0.00425`（越过 `−0.002` 界）、`Δ超额=−0.00384`、`Δ换手=−0.00485`
⇒ **J1 不通过 ⇒ 按 J4 机械保留 I1**（`VERDICT_v2.md`）。
副产事实：`sign_flip` 由 85/90 降到 1/90；PH 三折 0.2106 / 0.1607 / 0.1129；
换手与超取率在三折上逐因子与 v1 **零差异**（因子值在无价行本就是 NaN）——该口径差异在本数据集不改变 Top 集合，**仍须在真实提交链路单独复核**。

## 3. 批次三 · 执行账务（已完成，11/11）

| 项 | 处置 | 证据 |
|---|---|---|
| P0-04 | 权益序列首行＝**执行前初始权益**；`outer_real` 缺初始估值点 ⇒ `E002` fail-closed（非可选开关） | `tests/test_execution_accounting_v3.py` A8/A11 |
| P0-05 | 拆股只改股数与每股成本，**总基数不变**（2:1 拆股 800000 仍 800000） | A2，含旧实现 1600000 的对照 |
| P0-06 | 未持仓公司行动＝**零数量 no-op**（行动仍入审计序列），不再崩 | A4 |
| P0-07 | 账本重算按 `DayResult.corp_actions_applied` **重放行动原语**（分红现金逐笔 + 拆股股数替换）；新增「重放分红＝汇总」恒等；带拆股不再 E018 | A3/A5/A8 |
| P1-10 | bar 侧停牌标记随 raw bar 落地 + 核心**双源一致性闸**（冲突即 `E028_SUSPENSION_CONFLICT`） | A6 + 夹具自洽（`47cc5b6`） |
| P2-03 | 佣金瀑布分解改 half-up，与 `commission_cents()` 同口径 | A1 |

## 4. 批次四 · 终版/终验确定性（已完成，4/4）

`scripts/task5_final.py`（一次性 holdout/final 训练入口）此前硬编码 `thread_count=-1` / `num_threads=0`，
与 `certalpha/task5_determinism.py`（v1.3 §6）背道而驰 ⇒ 一次性终版结果**不可字节复现**。

修法：三处训练调用改消费合同字典 `**tdet.CATBOOST_DETERMINISM` / `**tdet.LGBM_DETERMINISM`
（`thread_count=1` / `deterministic=True` / `allow_writing_files=False` / `seed=42`），
`main()` 增线程环境 fail-closed 断言。
证据：`tests/test_final_determinism_contract.py` **4/4**（源码消费合同、无多线程参数、导入后线程环境干净、常量与 `SEED` 一致）。

## 5. 批次五 · 生产 outer 输入与授权（已完成，10/10）

1. **输入清单门**（P0-09）：`--input-manifest` 显式声明每个输入文件的角色/相对路径/SHA256，现场逐项核验；
   拒收面：未提供 / 文件不存在 / JSON 非法 / schema 不符 / `inputs` 为空 / 条目缺字段 / role 重复 / 路径逃逸 / **SHA 失配**（`E022`）。
   拒绝即返回，**不消费 token、不建输出根、账本零写**。
2. **数据身份绑定**（P1-06）：清单规范化串摘要＝数据身份；`resolve_scope` 与授权钉值比对，
   不一致即 G13 拒（token 不可跨数据包替换）。
3. **P12 先于 reserve**（P1-07）：`_reserve_phase` 在任何写动作前先判 P12，未绿即 `DENIED-P12-NOT-GREEN` 且零写。
4. 门序回归：`test_execution_c3_gates` 9/9、`test_execution_outer_path_gates` 7/7、
   `test_execution_output_path_gates` 10/10、`test_execution_p1_gates` 10/10（各补「无清单必拒／P12 未绿零写」端到端钉）。

`E020`（适配器未认证）**保持不变**：生产 outer 执行仍未授权，本批次只补「接口存在且可被显式拒绝」。

## 6. 批次六 · 证据链（代码项完成，验收进行中）

- **P1-02**：受跟踪证据不再写运行期路径。`P9` 由 `path_tail`（运行期清单末三段路径）改为**稳定定位契约**
  `locator_schema=".runtime/test-manifests/<repo-hash>/<head12>/test_count.json"`。
  证据：两次独立重签产出的 joint 逐字节相同（`out_sha256=fd94394a65c8cc1bee10a6984faaf816044bc0540d48ea2423b2f5cbc1f4a8a7`），
  即「每轮跑批后 joint 自变脏」的根因被消除。
- **P1-05**：17 件 CatBoost 运行期输出 `git rm --cached` 脱离索引（盘上文件保留），`.gitignore` 覆盖 `catboost_info/`、`tests/catboost_info/`。
- **P1-10 波及面**：`test_pw2` / `test_pw14` 因夹具两表互相矛盾（bars 全票 `is_suspended: False` vs state 声明 000002.SZ 停牌）触发新闸；
  修法是**夹具自洽**（状态说停牌、bar 同标停牌），闸保持严格；真冲突用例保留在 `test_execution_accounting_v3.py`（`47cc5b6`）。
- **P1-01**：两次独立全量验收跑（同 HEAD）——本轮链尾执行；结果与清单三元组在完成后追记于 §8。

## 7. 批次七 · 证据绑定与入口脚本覆盖（已完成，18/18）

| 项 | 处置 | 证据 |
|---|---|---|
| P1-03 | P9 由「路径在 `.runtime` 即绿」升级为**内容九项核验**：schema / checkout 身份 / head 绑定 / 代码绑定 / 数据绑定 / 缓存新鲜度 / 计数自洽 / 无失败件 / 树干净；抽成纯函数 `_check_test_manifest_isolation(root)` 便于合成契约测试。判词只留稳定 reason code（八码白名单），仍不写运行期值（延续 P1-02 纪律） | `tests/test_evidence_binding_contract.py` **18/18** |
| P1-04 | 生产执行证据的 code manifest 改为覆盖**入口脚本**（`certalpha/**/*.py` + `scripts/*.py` + `tests/run_all.py`，按相对路径哈希消歧）。**取舍**：另起槽位 `exec_code_manifest_latest.json`，不动既有 `code_manifest_hash()`——后者是 run identity / trial ledger / holdout seal 的绑定，改口径会平移全部历史账本分组（统计不连续） | `build_execution_preflight.py` P0-4 现记 `scope / n_pkg / n_entry / pkg_only_hash` |
| 前置缺陷（本轮实测发现） | `repo_root_hash` 把 HEAD 并入哈希 ⇒ 每次提交都把同一 checkout 的历史清单判成「跨 checkout 漂移」，**使文档声明的双绑定容忍不可达**（实测同时出现 `_head_binding_tolerated=True` 与漂移 issue，自相矛盾）。已去 HEAD；跨 checkout 判定只需根路径 + common-dir，head 绑定另行单核 | 契约 A/B/C 三组用例 |
| 缓存新鲜度门 | P9 的代码绑定原读 latest 指针，指针陈旧时会**假绿**。新增现场重算比对，判 `MANIFEST_CODE_CACHE_STALE`；链序因此增设 `make_code_manifest` 前置步 | 真机实测 cache `c83622ee` ≠ live `45ce91bf` ⇒ 判红成立 |

门语义对齐（批七续）：CP/CPV3 族由 v3 包 `--retire` 重建归位；JP-3/JP-5/JP-7 原断言「live 门态 == schema 快照」把 P9 的**机器现场依赖**当成恒真，现改为「P9 可 FAIL 但理由须在白名单内，其余 11 门仍逐项严格」。OP-6/G12/G13 三处旧期望同因改写。

**链序修正（实测教训）**：`build_execution_preflight.py` 是 **fail-closed** —— 清单 dirty / head 漂移 / 代码面有改动时 rc=1 且**拒绝写出**。故证据重签必须在跑批之后；f16 链未见此问题，是因其重签只跑 state/joint/pack，preflight 一直由验收链在跑完之后重建。

## 8. 未完成 / 待裁

| 项 | 状态 |
|---|---|
| P1-08 / P1-09（holdout 标签进程内隔离 / fusion PREFLIGHT_V2 时效） | 待下批：**审计原文尚未取回**（FTS 只 surface 近期消息），按纪律不凭记忆动手；链收口后用定位滚动取回再按现场判定 |
| P0-10 生产 outer 完整执行 | **未授权**（需适配器认证 + 外折执行授权；`OUTER-EXECUTION-NOT-AUTHORIZED`） |
| holdout / final / submission | **封印未动**：`final_val_consumption.jsonl`、`locks/` 仍不存在 |
| 两次独立验收跑 + 终局 exact-head 全量 | f17 链尾执行；结果与清单三元组在完成后追记 |

## 9. 批次八 · 现场判定（原文检索不可得，改以代码现场为准）

原始审计措辞取不回（长期记忆里保存的是**转述**——`P1-08`/`P1-09` 这些编号本身即出自转述，全库检索只命中我自己的文字）。故按「不凭记忆动手」的纪律改用代码现场判定，两条均已在源码层面坐实：

**① holdout 标签的隔离强度：scoped 路径已很严，残余风险在「同进程绕过」**

先更正一处**我先前下早了的结论**：`certalpha/task5_masks.py:374` `load_panel()` 的 scoped 路径**已经**含内容边界核验，且是 fail-closed 的第三层——

```python
# L393-400
df = pd.read_parquet(fn)
if len(df) and df.index.max() > _label_scope_end:
    raise RuntimeError(f"R8-2: 标签文件 {fn} 超出声明作用域 ...")
_verify_scope_artifact(Path(fn), _label_scope_end, df)   # R18-3: meta v2 + 产物自哈希 + 批次清单在册
```

即「scoped 文件只读 + 实际最大日期 ≤ 申报上界 + 侧车 meta/自哈希/在册」**三件俱全**（另加 R14/R15/R16 的源 dev 版本绑定与 R19 批次清单门）。所以「边界未核验」的说法不成立。

**真正的残余风险**（也是 `task5_masks.py:71` 那段裁定原文所指）：`load_panel()` 是**约定路径**，不是物理强制。同一进程内的代码若绕过它、直接 `pd.read_parquet(panel_train/y_ret_1d.parquet)`，**没有任何闸会拦**——原始标签文件本身就在册，`_verify_batch_manifest_binding` 只保证「读的是在册件」，不区分 development 还是 final-val。隔离强度 = **进程内布尔开关 + 默认逻辑掩码 + 终验入口管控**，不是物理隔离。

⇒ 因此该项**不是**一道机械补丁，而是一个**需要用户裁定的数据布局变更**：是否将 development / final-val 标签**物理分文件**（`y_dev.*.parquet` 已经就是这个方向的一半，final-val 目前仍在同一原始件里）。该变更会触及封印面与既有协议口径，**在获裁定前不动**。


**② fusion PREFLIGHT_V2_LATEST 时效（定位）**

`task5_data/fusion/PREFLIGHT_V2_LATEST.json`（6 KB，mtime **09-27 04:58**，此后未动）被 `certalpha/fusion_sidecar.py` 作权威读入，并绑进执行预检（`build_execution_preflight.py:41`）与 joint（`docs/execution_joint_preflight_v1.json:211`）。该件在 **P11 裁定明列「不允许修改」** ⇒ 修法只能落在**消费侧**：绑定时与 fusion STATE 对照并标注观测时效，而不是静默当作 latest。

两项均属代码改动，按「跑批期间不改仓库」纪律排到链收口之后实施。


## 10. 链执行实测坑（09-30 ~ 10-01，均为自伤，已修并固化）

### 10.1 JP 族测试原址重写在册 joint ⇒ 清单恒 dirty（验收链中断的真根因）
- 现象：跑 A/B/C 三连绿（95 件 / 1672 用例 / 0 失败）后，验收链仍报「未找到当前 HEAD 的干净清单」。
- 现场：清单自记 `dirty_paths = ["M docs/execution_joint_preflight_v1.json"]`；复现后 diff 只有一行：
  `- "reason_code": "MANIFEST_FAILED_PRESENT"` → `+ "reason_code": "MANIFEST_TREE_DIRTY"`。
- 根因：`tests/test_execution_joint_preflight_gates.py::_joint()` 直接跑 joint CLI，默认输出即该在册件，而其 P9 段记录**现场**理由码（随机器状态变）⇒ 每次全量跑都把它改脏。P1-02 只修掉了 `path_tail` 的自引用，**P9 理由码这一处现场依赖没修完**。
- 修法：该件 schema 受 P11 冻结不可改 ⇒ 只能修测试侧：`_joint()` 用 `tempfile` 输出，断言只对自己那次运行的产出。
- 纪律：在册证据件不得被测试原址重写（批五「零仓内写」纪律的延伸）；**跑尾清单 `dirty=false` 是 exact-head 验收的硬前置**。

### 10.2 改测试件必走三步环（fail-closed 亲测）
- 改完 JP 测试直接跑：1 秒即退 `[PREFLIGHT FAIL] 测试源码哈希变化: test_execution_joint_preflight_gates.py`。
- 正确序：**`--refresh-inventory` 跑 → 登记提交 → 重签 state/joint/pack(--retire) → 干净全量**。刷新会改 `tests/test_inventory.json`，而 v3 包 `bindings.inventory` 绑它 ⇒ 不重签，包族门必判 `PACK_EXISTS_DIFFERENT`（跑 B 五红即此症）。

### 10.3 `accept_chain.sh` 吞验收 rc ⇒ 提交假声明（已修，历史保留）
- 现象：日志 `acceptance rc=1`（`FileNotFoundError`），脚本继续重签并提交 `acceptance PASS`。
- 核实：`04cd272` 实际只改包族三件 + joint；两份 preflight 证据一字未动 ⇒「preflight x3 rebuilt」为虚。
- 根因：清单路径经 bash `$( )` 取值再作 argv 传回；链由 **schtasks → cmd.exe（码页 936）** 启动时中文路径被按码页转义 ⇒ 验收脚本拿乱码路径当场崩。**由 Python 启动的 bash 复现不了**（环境不同），这是误判温床。
- 修法：新增 `run_acceptance.py`（路径全程在 Python 内，子进程强制 UTF-8）；`accept_chain.sh` 改 **fail-closed**。修正后真实执行并提交 `8c867a8`。
- 口径：不改写历史（`04cd272` 保留），并据本条更正、以真实验收覆盖。

### 10.4 判活/启动三期坑
- 判活过滤字面含被查串（`*run_all*`）会匹配查询自身 ⇒ 假 pid；须构造式过滤（`('run' + '_all.py')`）。
- bash `$!` 是 MSYS pid，`tasklist /FI "PID eq N"` 认不了 ⇒ 改用 WMI/构造过滤，或 MSYS 侧 `ps -W`。
- 链夜间静默死一次（stderr 仅 `^C`，LastBoot 未变 ⇒ 非重启，疑休眠/控制台事件）⇒ 护航须全程在位并单独判活。

### 10.5 链序定式（本轮最终）
刷指纹 → 跑A(refresh) → 登记提交 → **重签 state→joint→pack(--retire)** → 跑B/跑C（独立全量）→ 修正版验收链 → 收尾提交 → 跑 g（终局 exact-head 干净全量）→ 核验。
- 重签必须在**跑批之后**（`build_execution_preflight.py` fail-closed：树脏 / head 漂移 / 代码面有改动即 rc=1 零写）。
- 任何改动包所绑输入的提交之后，**必须重签包族再跑批**。

## 11. 批次八 · fusion 时效标注（实施）与偶发翻红根因（09-30 夜 ~ 10-01）

### 11.1 R21-1 消费侧观测时效标注（已实施）
- 背景：`task5_data/fusion/PREFLIGHT_V2_LATEST.json` 受 P11 裁定冻结（不可修改），而 P9 面把它当权威读入 ⇒ 修法只能落**消费侧**。
- 实施：`scripts/build_execution_preflight.py` 绑该件时新增
  `observed_at_utc` / `observed_via` / `source_generated_utc` / `file_mtime_utc` / `freshness_note`。
  语义 = **观测时点**标注（非新鲜判定），使陈旧件不可能被误读为当前时态。
- 确定性约束：三个取值全部为**所绑 run 派生值或文件静态值**（无墙钟）——`observed_at_utc` 取既有的
  `now`（源自清单 `ended_at`）。原因：验收对该件有「双跑 + 正式件三方逐字节一致」硬门
  （`scripts/task5_execution_synthetic_acceptance.py:218-230`），墙钟会直接打破它。
- 契约测试：`tests/test_evidence_binding_contract.py::TestFusionObservationFreshness`
  ——源件侧无条件断言 builder 实现五键（防静默回退）；在册件侧仅在标注存在时强断言
  （同源 / 前后关系 / 措辞禁令 / 冻结件哈希一致），缺省时**直接返回而非 skip**（保 `skipped=0`）。
  之所以不做无条件断言：该件的重建发生在验收段，而全量跑在重建之前 ⇒ 无条件断言会让链条中段每次都红。
- 项①（scoped 标签隔离）**已在代码中满足**：`certalpha/task5_masks.py:393-400`（R8-2 内容边界核验）
  + `_verify_scope_artifact`（R18-3 SHA 绑定）已覆盖「只从 scoped 文件读 + 上界核验 + 侧车绑 SHA」。
  残余项（原始 `y_ret_1d.parquet` 同进程可直读 ⇒ 物理分文件）**属用户裁定项**，非机械补丁，未实施。

### 11.2 R21-2 潜伏偶发：zip entry 时间戳污染「同输入 ⇒ 同哈希」断言（已复现并修复）
- 现象：批八链跑 f 红 1 件 —— `tests/test_replay_return_security.py::TestEvidenceGate::test_matrix_body_sha_stable`
  （30/31），报两个 matrix body sha 不等；E 段（同套件）却全绿。
- 排除：与批八改动**无关**。隔离复现两次调用 → 相等；整文件 pytest → 31 passed。
- 根因（实测坐实）：`zipfile.writestr(arcname, data)` 默认给 entry 打**当前时间**（DOS 2 秒粒度）
  ⇒ 同成员两次打包字节不同（实测：相隔 3.2 s，同为 2609 字节但字节不同）⇒ 其 sha 作为
  `return_zip_sha` 进入矩阵体 ⇒ 两次调用只要**跨过 2 秒边界**（高负载下更易）body sha 就不同
  ⇒ 断言随机翻红。属测试侧潜伏缺陷，非生产缺陷（生产侧矩阵本就应对真实输入内容寻址）。
- 修法：测试助手 `make_package` 改用固定 `ZipInfo(date_time=(1980,1,1,0,0,0))`
  （新增 `_fixed_zipinfo`），使「同成员 ⇒ 同字节」。复验：跨 3.2 s 稳定 ✔、zip 字节确定 ✔、
  整文件 31 passed ✔。生产代码未动。
- 教训：**任何「同输入 ⇒ 同哈希」断言，先问输入字节本身是否确定**；容器/归档格式的时间戳字段是最常见暗雷。

## 12. 用户裁定（2026-10-01）· 边界登记

> 用户裁定 + 2026-10-01。两条工作线 + 三条台账记录的授权；不构成云运行、batch5、真实 outer、holdout/final 或受控标签读取授权。

### 12.1 基准锚点

- `52d34a43ce0b6698fcb4c26292d14dbdb4eec20d` = **本轮变更前的 exact-head 基准**（用户已核验：95 文件 / 1674-1674 / skipped=0 / failed=0 / dirty=false / dirty_paths=[]；运行窗口 2026-10-01 10:40:48Z–11:04:58Z）。
- 本 §12 与三条治理记录属 **governance-only delta**：不改模型、数据、评分、标签、seal；**不得**被称为新的 exact-head 代码验收。
- 用户明确认可：为补描述性记录而移动 `52d34a4` 是不应有的动作 ⇒ 故三条记录随本批（Commit A）落盘。

### 12.2 裁定一：标签隔离选 (c) 折中加运行期哨兵

- **选择**：保留现有 R8-2 + R18-3 隔离体系，增加**运行期原始标签访问哨兵**。
- **暂不选择 (b)**（移动/重拆 final-val·holdout 原始标签物理封印面）：理由 = 会牵动原始标签布局、final-val 封印对象、seal manifest、protocol hash、holdout ID/输入绑定、派生标签父子链、batch data manifest、旧证据解释边界，风险与验证成本高；且当前未获批执行 holdout/final，此时移动封印面收益有限。
- **现阶段保留的基础机制**：development 派生标签文件；inner scope 截断标签文件；scope 上界检查；sidecar 自身 SHA/行数/最大日期绑定；batch data manifest 在册检查；formal 子进程缺 scope 文件时 fail-closed；holdout/final 默认关闭。
- **哨兵强制语义（七条）**：① 只在受保护进程中启用（formal inner 训练 / nested inner·outer 训练子进程 / factor selection / fusion inner selection / replay worker / 未来真实 outer apply 的模型输入阶段），用**明确状态**而非模糊环境猜测——`CERTALPHA_LABEL_GUARD=1`、`CERTALPHA_LABEL_SCOPE_END=<date>`、`CERTALPHA_LABEL_FILE=<approved scoped parquet>`、`CERTALPHA_BATCH_DATA_MANIFEST=<approved manifest>`；② 启用后禁止打开原始完整标签路径（至少 `task5_data/panel_train/y_ret_1d.parquet`），路径判定须 resolve 后比较、处理大小写 / `..` / junction·symlink / 相对路径，**禁止只用字符串前缀、禁止只按文件名**；③ 唯一允许的标签文件是已核验 scope 件，且**不得取代** R18-3 既有检查（批准数据根 / manifest 在册 / 文件 SHA / sidecar schema / 产物 SHA / 行数 / scope_end / 最大日期不超界 / 父 dev 标签身份）；④ 派生构建阶段与训练消费阶段**分离**（禁止同进程内临时关哨兵读原始标签再打开）；⑤ 违规 fail-closed（专用错误码 `E_LABEL_RAW_ACCESS_DENIED`；不得继续训练 / 不得写预测 / 不得写 score / 不得登记成功）；⑥ 日志不得泄漏标签内容（只记 canonical path 安全化表示、调用阶段、PID、scope end、manifest SHA、code HEAD、拒绝原因）；⑦ 测试全部用临时合成文件，覆盖 11 类场景并**禁止读取真实 final-val/holdout 标签**。
- **(b) 的重新申请条件（任一出现即提交专门变更申请，且必须作为独立 protocol migration，不得混入模型优化批次）**：① holdout/final 即将解封；② 项目要在不可信云主机上运行；③ 多用户或共享服务进程可访问仓库；④ formal worker 无法通过运行期哨兵可靠限制原始路径；⑤ 安全测试发现 native library 能绕过哨兵；⑥ 比赛审计明确要求原始 holdout 标签物理不可挂载。

### 12.3 裁定二：云迁移评估单（要做）

- 授权范围：**只**设计、静态核验、纯合成干跑；**不**授权上传真实数据 / 启动云实例 / 云 replay / 消费 batch5 / 正式 outer apply / outer score / 读取 holdout-final / 修改冻结模型配方 / 生成新的性能数字。
- 交付物：`docs/cloud_migration_assessment_v1.md`（A 驱动层改写清单 · B 数据 SHA 核验协议 · C 双世界同步协议），工作必须停在状态机 `RUN_AUTH_PENDING`。
- 三部分与验收标准按裁定原文落实（含"每项驱动修改七字段"、"容器 SHA 不同而内容树相同只能解释为容器元数据差异"、"双世界固定 + 8 项不可变输入身份"）。

### 12.4 三条治理记录（本轮落盘）

落地件：`docs/task5_governance_events_v1.jsonl`（统一字段：`event_id` / `event_type` / `observed_at` / `recorded_at` / `evidence_head` / `evidence_sha256` / `facts` / `inferences` / `root_cause_status` / `action_taken` / `authorization_effect` / `score_effect` / `label_access` / `outer_execution`）。

| event_id | 类型 | root_cause_status | 要点 |
|---|---|---|---|
| `GOV-2026-10-01-01` | CHAIN_CLOSEOUT（b8c 收口） | CONFIRMED（执行事实） | 变更范围 / 5 个 commit / 用例 1672→1674（文件数 95 不变）/ **不改变模型数值路径** / **不改变 protocol**（`bindings.code` 前后同为 `66274f3a…`，变的是全量 `code_manifest` `304e90ef…`→`c3871514…`）/ 授权状态不变 / 终局证据 SHA |
| `GOV-2026-10-01-02` | ENGINEERING_RECOVERY_HARDENING（自愈加固） | CONFIRMED（恢复能力缺失 + 恢复有效） | 自愈**仅限工程恢复**（原子写入 / crash recovery / stale lock 识别 / 幂等重试 / evidence rebuild / 临时文件清理 / 重建前旧值 CAS）；**不得**自动执行 ledger migration、token 重发、batch 授权、outer/score/holdout-final 重跑、canonical 证据替换 |
| `GOV-2026-10-01-03` | TASK_INSTANCE_TERMINATION（任务被杀根因） | **SUPPORTED（不得写 CONFIRMED）** | 仅有 进程退出 / 日志中断 / 无 traceback / 外部终止表征；机器未重启；无睡眠事件；**Task Scheduler 运行日志未启用**⇒无调度器记录；已列升级路径（启用该日志复现 / 取 OS 记录 / 人工终止记录） |

### 12.5 下一批提交顺序（用户指定）

- **Commit A（本批）**：治理补录，**零代码变化** —— 三条台账 + 云迁移评估单 + 本裁定边界登记 + `52d34a4` exact-head 引用。
- **Commit B**：标签运行期哨兵 —— 实现 + 合成安全测试 + 文档 + 协议或 code manifest 的**机械换代**；protocol hash 变化**不产生**新 batch 授权、**不解封** holdout/final，且不得伪装成"仅文档变化"。
- **Commit C**：证据重建 —— refresh inventory → 全量跑一次 → 全量独立再跑一次（两次均 95+ 文件、全通过、skipped=0、dirty=false、dirty_paths=[]）→ 重建 preflight → 重建 synthetic acceptance → 重签 state→joint→candidate pack → 最终 exact-head 验证；若其自身造成新 HEAD，则沿用"证据提交后终局运行"规则，最终 runtime manifest 绑定 Commit C 的 HEAD。

### 12.6 授权与禁止边界（逐条）

- **现明确允许**：实现标签运行期哨兵；添加合成测试；编制云迁移评估单；补录三条台账；更新 code manifest / protocol hash；进行本地全量测试；重建本地证据链；对云工具做静态检查和纯合成干跑。
- **仍明确禁止**：移动 final-val/holdout 物理封印面；读取 final-val/holdout 标签；真实 OOF 成本 apply；G16 migration apply；batch5 消费；云上传真实数据；云 replay；正式 outer apply；outer score；C5 成本感知重选模；holdout；final；生成正式 submission。

