# 项目配置域（profiles）— 材料与证据不跨域引用

三个独立项目共享底层能力，但**指标、口径、证据、材料严格分离**（用户贴文《项目全面优化结论》§二，2026-10-06 裁定）：

| 域 | 内容 | 权威口径文件 |
|---|---|---|
| `pku_certalpha/` | 北京大学复赛 · CertAlpha AI 量化工作台 | `claims.json` |
| `shenzhen_task5/` | 深圳数据分析赛题五 · 三折 OOF/融合/成本/治理 | `claims.json`（引 closeout 系列） |
| `paper_flat_region/` | 论文 · 横截面区域研究 | `preregistration.json`（引 preregistration_v1.yaml） |

规则：

1. 每次运行/宣称必须声明 `project_profile`。
2. 深圳 Task5 的 `fold_equal=0.36829`（provisional、无成本）**不是** CertAlpha 工作台的产品效果证明。
3. 论文实验结果不进比赛材料；比赛材料不引论文未冻结结论。
4. 正式全量回归证据（`run_all.py` + `test_inventory.json` 封存）属域内证据，跨域引用须原样带出处。
5. 违规检查：深圳口径走 `scripts/check_closeout_claims.py`（须绝对 `--root`）；北京域走本目录 `claims.json` 的 `claim_rules`。
