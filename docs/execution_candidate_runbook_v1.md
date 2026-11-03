# 执行成本对照 — 真实 OOF apply 候选包 runbook (v1)

> # OUTER-EXECUTION-NOT-AUTHORIZED
>
> **本包只备命令与清单，不执行、不下载、不生成任何真实结果文件。**
> 在取得独立书面授权并完成文末「授权检查」全部条目之前，任何 outer/holdout/final
> 加载与 apply/score 均为协议禁止行为（`docs/execution_protocol_v1.2.json` →
> `boundary.forbidden[0]`）。当前机器可读授权名单
> `boundary.authorized_capabilities` **不存在** → CLI G13 能力级闸对 outer/holdout/final
> 一律 fail-closed 拒绝（已由 `tests/test_execution_c3_gates.py::test_g13_authorization_gates`
> 验证：无 token / 伪 token / 有 token 无授权 全部 rc=1）。
>
> 协议版本：**v1.2**（`retired_source_execution_cost_v1_2`；场景枚举冻结版，数据输入契约条款自 v1.1 逐字继承）。v1 因印花税单位错误已 superseded，
> 见 `docs/execution_protocol_v1_erratum.md`；v1 旧哈希禁止用于任何真实运行。

- 阶段定位：规格 §11 C4（真实 OOF apply 候选包）；上一阶段 C3 已退出（G8/G12/G13 全绿）。
- 活动候选包：`docs/evidence/execution-outer-candidate-v3`（当前活动版本，
  由 `scripts/retired_source_execution_candidate_pack_v3.py` 构建）。v2 候选包与 v2 构建器
  因 P11 输出路径归一化修复被 v3 显式 supersede，**字节冻结为历史证据**
  （三枚冻结 predecessor SHA 钉于 v3 构建器 `V2_EXPECTED`，并登记在
  v3 包内 `candidate_manifest.json` 的 `supersedes` 字段）；v2 保留作历史证据，
  不用于未来授权。
- 协议钉值：`docs/execution_protocol_v1.2.json`
  `sha256=4b5c53781270f0c8db7893e10144dd340a166e87cfc2ad7df692a68c875ab3b3`
  （与 `docs/execution_protocol_v1.2.md` 交叉钉，preflight `protocol_crosspin` 校验；
  协议三版同钉: v1 `32fbf15c…` / v1.1 `d08e05de…` / v1.2 `4b5c5378…`；v1 因印花税单位错 superseded（erratum），v1.1 为 v1.2 冻结前代）。
- 单次纪律：取得授权后，在**冻结 prediction** 上单次运行；禁止用 outer 成本后结果
  挑选滑点/冲击系数/TopK/换仓频率/λ/模型（协议 `boundary.forbidden[1]`）。

---

## 1. 授权检查（全绿之前禁止执行第 3 节任何 run 命令）

| # | 检查项 | 通过条件 | 当前状态 |
|---|---|---|---|
| A1 | 协议重新授权（能力级） | 外部裁决（用户/评委会）在 `execution_protocol_v1.2.json` 的 `amendments` 追加记录，并在 `boundary` 写入 `authorized_capabilities: ["outer_execution_postprocess"]`（能力名显式收窄为"只做事后加工"）与 `explicitly_denied: ["holdout_read", "final_read"]`；重钉 md 交叉哈希 | **未授权（缺 authorized_capabilities）** |
| A2 | scope token 签发 + 一次性账本 | `gates_authorization.scope_token_sha256_prefix` 写入协议并由裁决方签发一次性 token（token 绑定 capability=`outer_execution_postprocess`、协议新哈希、prediction/market manifest SHA、output_dir、run_id、max_runs=1、有效期）；运行期账本 `docs/execution_score_once.jsonl` 按 AUTHORIZED→STARTED→PUBLISHED→CONSUMED 记事件，**同 token 再授权拒绝（不可重放，账本只存 sha256 前 16 位指纹）** | **未签发** |
| A3 | 数据权限 | 只读挂载 outer 预测与行情；不写回任何项目路径；不触碰 `retired_source_data/fusion/STATE.json` 与收尾冻结件 | 待执行时核验 |
| A4 | preflight 全绿 | `retired_source_execution_audit.py preflight --scope outer --phase check --out "$(cd .. && pwd -W)/execution_outer_v1" --scope-token <token> --official <official文件>` rc=0，且 `scope_gate.detail.outer == "allowed"`（E6 复核 2026-09-29：缺 `--scope outer` 会落 synthetic 默认而 rc=0 **假绿**；`--out` 相对 `..` 形态被 P11 判"仓内"而恒 FAIL，**须运行期绝对路径且 Git-Bash 用 `pwd -W`**——实测对照见 §3 注与命令计划「E6 复核登记」复核 1/3） | **当前必然 rc=1（设计如此）** |
| A5 | 测试清单隔离 | preflight `test_manifest_isolation.pass=true`（清单在 `.runtime/test-manifests`，不落共享 `data/manifests`） | 取决于最近一次全量 run |
| A6 | 单次运行声明 | 执行者书面确认：只跑一次，结果无论好坏均原样披露，不做参数回调 | 未确认 |

## 2. 输入清单（全部哈希钉定；任一不匹配即中止）

| 输入 | 期望 | 钉法 |
|---|---|---|
| 冻结 prediction（OOF） | 文件 sha256 == 授权文件记录值 | `sha256sum <pred>` 与裁决件比对 |
| outer 日行情 bar（open/high/low/close/volume/amount/涨跌停价） | 只读；单位校验在 `MarketBar.from_record`（amount×价格口径 ±20% fail-closed） | 载入即 `E002/E004/E007` 严格校验 |
| outer 状态表（listed/st/suspended/board/listing_date/currency） | 与 bar 同日；`currency=CNY`，board 枚举内 | `InstrumentState.from_record` fail-closed |
| ADV20 / σ20（asof=t 收盘，不足20日降级规则=协议 impact 网格） | `history_days<5` → 冲击取 cap（最保守） | `LiquiditySnapshot` + 协议 `impact` |
| 费率日历 | 版本化历史区间（卖出 2023-08-27 前 **10bps**=0.1% / 08-28 起 **5bps**=0.05%，P0 修正见 erratum） | `execution_rates.RateCalendar` 空洞→`E009` |
| 协议文件 | sha256 == 本文件头部钉值 | preflight `protocol_crosspin` |

## 3. 命令（只备不执行；路径按仓库相对）

```bash
# 步骤0 — 生产 preflight (check 只读零写; E6 复核后权威形态, 与命令计划步骤0 逐字同源)
#   未全绿前 rc=1 (G13 fail-closed)。--out 是 P11 执行输出根 (check 只验不建),
#   与步骤1/2 的证据包目录 evidence_execution 分列; 实测裸 preflight 会落 synthetic
#   默认而 rc=0 假绿, 对照见命令计划「E6 复核登记 (2026-09-29)」。
#   --out 须运行期绝对路径: 相对 `../execution_outer_v1` 因 `..` 不归一被 P11 判"仓内"
#   (isolated=false) ⇒ P11 恒 FAIL (复核 3); 文档禁写死本机盘路径 (包门 CP-7) ⇒ 用
#   "$(cd .. && pwd -W)/execution_outer_v1"。Git-Bash 必须 `pwd -W` (原生 D:/): 裸 `pwd`
#   得 /d/…, 原生 Python 视为非绝对并继承盘符 ⇒ planned_root 静默改址 D:\d\…。
python scripts/retired_source_execution_audit.py preflight \
    --scope outer --phase check \
    --out "$(cd .. && pwd -W)/execution_outer_v1" \
    --scope-token <授权签发的token> --official <official_gross文件路径>

# 步骤1 — 单次 outer 运行 (授权后; scenario=outer 走三道闸)
#   --out evidence_execution/ = 证据包落点 (与步骤0 的绝对隔离输出根 execution_outer_v1 分列)
python scripts/retired_source_execution_audit.py run \
    --scenario outer --scope-token <token> \
    --out evidence_execution/ \
    --top-pct <协议 selection 缺省> --capital-cny <协议 capital_grid 情景> \
    --participation <协议 participation_grid> \
    --slippage-bps <协议 slippage 网格 2|5|10> --impact-k 0.5 \
    --commission-rate-bps 2.5 --min-commission-cny 5

# 步骤2 — 证据包校验 (G11: 产物/policy/代码/输入哈希)
python scripts/retired_source_execution_audit.py verify \
    --root evidence_execution/ --name exec-outer

# 步骤3 — 报告产出: 包内 report.html 与 metrics.json 同源 (禁止二次录入数字)
# 回滚: 未发布 = 零变更 (stage 暂存); 已发布 = 删除 exec-outer/ 目录即回滚 (原子 rename 语义)
```

- 资源预估：合成基准单日毫秒级；outer 单次 apply/score 线性于交易日数 × 截面宽度，
  预估 <10 分钟 CPU、<1 GB 内存、证据包 <50 MB；无需 GPU、无需网络。
- 输出路径：`evidence_execution/exec-outer/`（`publish_evidence` 目录级单次改名发布；
  同名异内容拒覆盖 → 零变更；重跑同内容 → `unchanged` 幂等）。

## 4. 结果披露约束（授权后仍生效）

1. 三口径并列：official gross / execution gross / execution net 同屏，**禁按数值择优**（R16/R17 纪律）。
2. 成本瀑布 11 层按协议 `waterfall_order` 序，恒等残差 ≤1 分。
3. 容量曲线标注「情景估算，不宣称真实市场容量」；冲击标注 `impact stress`（无逐笔校准）。
4. 0.36829 = provisional development OOF、无成本口径 — 本包不改变其定义。
5. 结果文件只进证据包原子发布，不改写任何既有收尾冻结件。

## 5. 边界回顾（为何现在不能跑）

协议 `boundary.forbidden` 现状冻结三条：对正式 outer 预测 apply/score / 访问
holdout/final / 云 replay / 消费第5批；用真实 outer 成本后结果挑参数；把情景成本描述成
逐笔真实成交成本。C0–C3 的全部产出（协议、纯函数核心、闸门、CLI）正是把「未来某天
拿到授权」这件事变成**一条可核验命令链**——授权未至，链条空转，rc=1 即是它在正常工作。

---
*v1.2 · 2026-09-28 · 协议 retired_source_execution_cost_v1_2（数据契约条款继承 v1.1）· 只备命令不执行 · 无真实结果文件*
