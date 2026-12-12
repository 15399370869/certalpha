"""工程路径单一真相源 — 相对位置 + 环境变量覆盖, 迁移后不再硬编码绝对路径.

解析规则 (以本文件位置 ai挖掘因子/certalpha/certalpha/_paths.py 为锚):
    HERE        = .../ai挖掘因子/certalpha/certalpha   (包目录)
    PKG_DIR     = .../ai挖掘因子/certalpha             (工程根)
    PROJECT_ROOT= .../ai挖掘因子                        (含 certalpha/ 与 data/)
    DATA_DIR    = $CERTALPHA_DATA 或 PROJECT_ROOT/data
    NOTES_DIR   = DATA_DIR                              (知识库 markdown 笔记)
    CACHE_DIR   = DATA_DIR/exp_data                     (HS300 后复权快照)
    RUNS_DIR    = PKG_DIR/certalpha_runs                (运行产出)

覆盖: 设环境变量 CERTALPHA_DATA 可把数据目录指向任意位置 (如原 research_notes).
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
PROJECT_ROOT = os.path.dirname(PKG_DIR)

DATA_DIR = os.environ.get("CERTALPHA_DATA") or (
    os.path.join(PROJECT_ROOT, "data")
    if os.path.isdir(os.path.join(PROJECT_ROOT, "data"))
    else os.path.join(PKG_DIR, "data"))   # 参赛包回退: data/ 随包解压在项目根内
NOTES_DIR = DATA_DIR
CACHE_DIR = os.path.join(DATA_DIR, "exp_data")
# A frozen worker reads code locally but must share the original evidence stores.
ORIGIN_DIR = os.environ.get("CERTALPHA_EXPERIMENT_ORIGIN") or PKG_DIR
RUNS_DIR = os.environ.get("CERTALPHA_EXPERIMENT_RUNS") or os.path.join(ORIGIN_DIR, "certalpha_runs")

# 稳定(不可被 workdir 清空覆盖)的辅助目录 — 全部集中在 PROJECT_ROOT/.locks/
# N5(2026-09-08 审计): 测试进程若不重定向, 会把合成试验写进生产台账(实测污染
# 1,881 条 + 全局计数虚高)。除 CERTALPHA_DATA 外增设 CERTALPHA_LOCKS 覆盖,
# run_all.py 统一设临时目录 —— 测试台账/事件流默认落到测试沙箱, 生产零接触。
LOCKS_DIR = os.environ.get(
    "CERTALPHA_LOCKS", os.path.join(PROJECT_ROOT, ".locks"))
TRIAL_LEDGER_FILE = os.path.join(LOCKS_DIR, "trial_ledger.json")
SEED_LEDGER_FILE = os.path.join(LOCKS_DIR, "seed_ledger.jsonl")
CODE_MANIFEST_DIR = os.path.join(DATA_DIR, "manifests")   # 跟数据一起, 体现"代码↔数据"链
CODE_MANIFEST_LATEST = os.path.join(CODE_MANIFEST_DIR, "code_manifest_latest.json")
# 审计 P1-04 (批七): 生产执行证据专用 code manifest —— 覆盖 certalpha/** + scripts/*.py
# + tests/run_all.py (入口脚本), 与既有 pkg-only code_manifest_hash() **并行**。
# 单列 latest 指针: 后者是 run identity / trial ledger / holdout seal 的既有绑定,
# 改其口径会平移全部历史账本分组 (统计不连续), 故不共用槽位。
CODE_MANIFEST_EXEC_LATEST = os.path.join(
    CODE_MANIFEST_DIR, "exec_code_manifest_latest.json")
