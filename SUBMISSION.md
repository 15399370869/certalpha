# 参赛附录入口

完整参赛文档见上级目录 **`SUBMISSION.md`**（北大金融 AI 智能体创新大赛·方向二）。

## 一句话总览

CertAlpha 是 AI 驱动的纪律化因子挖掘智能体，核心叙事是"**可证明的防过拟合纪律**"。LLM 提假设 → 5 道闸门强约束 → 一次性封存终审 → 失败同等入档。详见 `../SUBMISSION.md`。

## 本工程快速证据链

| 实验 | 路径 | 关键发现 |
|---|---|---|
| D3 真实数据全链 | `certalpha_runs/d3_real/` | f3 传统反转在全样本口径下唯一幸存；SLP 因子因 δ_P 参数族 PBO=0.707 被拒 |
| D3+holdout（一次性封存） | `certalpha_runs/d3_holdout/` | f3 在 train 全过但封存段 IC 衰减到 0.0065 z=0.68 → 被 holdout 抓出 OOS 衰减 |
| D3+P1（中性化+可成交） | `certalpha_runs/d3_p1/` | 5 因子结论不变；f3 holdout IC 0.0065→0.0043（更弱）；低波/SLP 中性化 R² 17%/16% |
| 真实 LLM 闭环 20 轮 | `certalpha_runs/d3_agent_real/` | DeepSeek 实调 100% JSON 服从；4 个 AI 生成因子过 train 后全部死于封存 |

## 一键复现

详见 `../SUBMISSION.md` 第七节。当前全量 **233/233 测试通过**（43 个独立脚本, `python tests/run_all.py` 单一权威计数, 以 `data/manifests/test_count.json` 为准）。