# scripts/fixtures/ — 测试/演示夹具

## theory_registry_sample.jsonl

**这是构造样本, 不是真实文献证据。**

用途: 演示 `scripts/theory_guided_arms.py` (§九 搜索侧接线的可运行入口) 的分派逻辑 ——
登记表读入 → 字段族/机制族证据统计 → mine 池准入 → bandit 理论先验 → 池内选臂。

三行分别代表三种候选状态, 由 `hypothesis_registry.jsonl` 的真实字段构成:

| hypothesis_id | evidence_status | 字段族 | 演示的分支 |
|---|---|---|---|
| HYP-SAMPLE-001 | VERIFIED_THEORY_CANDIDATE (T3) | volume | 唯一能进 mine 池的字段族 |
| HYP-SAMPLE-002 | EXPLORATORY_IDEA_ONLY (T2) | price | price 族只落沙盒 + 负面先验 |
| HYP-SAMPLE-003 | NO_HYPOTHESIS | — | 被丢弃, 不入任何池 |

识别: 每行 `url` 前缀为 `constructed://`, 运行入口会自动打印"含构造样例行"告警。
**禁止**把本文件当作真实理论证据引用, 也禁止用它生成参赛/答辩结论。

真实登记表的产出路径: `paper_miner.run_pipeline` → `gate_factors` 写
`<notes_dir>/hypothesis_registry.jsonl` (门控后的真实证据链候选)。
