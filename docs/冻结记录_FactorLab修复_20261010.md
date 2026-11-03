# FactorLab 修复冻结记录（2026-10-10，裁定顺序第 5 项）

> 本记录只证明**"当前修复可审计复现"**，不含、不隐含任何因子有效性结论。
> 上位令文：`docs/证据链改造_文献假设闸门_20261010.md`；裁定原文：`docs/裁定台账_文献假设证据闸门_20261010.md`。

## 1. 冻结对象与边界

| 项 | 内容 |
|---|---|
| 冻结范围 | 关键代码（证据单元/闸门/KB 分级/搜索侧接线）、协议（profiles/*.json）、回归测试、本文档 |
| 不在范围 | 运行产物（`certalpha_runs/**` 数据文件、`*.parquet`、`*.log`）、`Temp/`、`data_wind/**`、临时 sha 记录 |
| 有效性结论 | **无**。本冻结仅覆盖"入库候选携带可审计证据链"这一层，不产生任何因子有效性主张 |

## 2. 冻结 commit 与树状态

```text
commit   3f442da11d401a64ea33fb6eb175e851b3b5b14c
tracked 树   git status --porcelain -uno → 0 行 (净)
未跟踪       189 条，全部为运行产物/数据目录 (策略见 .gitignore 头: "运行垃圾与产物 — 永不入库")
被冻结关键件均 tracked (git ls-files --error-unmatch 8/8): 
  certalpha/kb_rag.py, certalpha/evidence_units.py, certalpha/hypothesis_evidence_gate.py,
  scripts/hypothesis_gate_tests.py, scripts/kb_source_meta.py,
  scripts/kb_backfill_queue.py, scripts/evidence_card_audit.py, requirements.lock
```

本轮提交链（自证据链改造起）：

| sha | 内容 |
|---|---|
| `47adfeb` | 主体改造：EvidenceUnit + H1–H12 闸门 + prompt v2 双态合同 + 反方审稿 |
| `5b24f1c` | 文档补记 |
| `a0b6016` | §九 搜索侧接线（theory_policy / bandit 先验 / 池准入 / PoolLeakError） |
| `28b8c4d` | 文档回填 sha |
| `a34723e` | §七 标签复核 + §六 KB 来源分级 |
| `420e413` | 文档回填 sha |
| `d77c1d3` | **第 1 项** §12.3 裁定落地（S4 兜底 + 统一元数据 + 回填通道） |
| `74bbed1` | 文档回填 sha |
| `2daa02b` | **第 2 项** 证据卡逐字引用验证（verify_citation 13 项 + 审计 CLI） |
| `380ca0d` | **第 3 项** 闸门接线（CITATION_METADATA / SOLE_S4_EVIDENCE 非 H 令牌） |
| `9065baa` | **第 4 项** 来源回填与升级队列 |
| `3f442da` | **第 5 项** 关键代码/协议/测试入 Git + 运行态落 gitignore |

## 3. 干净 checkout 全量复跑（实跑记录）

```text
位置   %LOCALAPPDATA%\Temp\clean_checkout_20261010   (git clone 自上述 commit)
HEAD   3f442da11d401a64ea33fb6eb175e851b3b5b14c     status --porcelain → 空
语料   代码取自干净 checkout；知识库为外部数据工件，用
       CERTALPHA_DATA=D:/Quantity Finance/ai挖掘因子/data 钉住
       (不钉时 PROJECT_ROOT/data 解析到 clone 同级, 语料缺失 → H9/H11/H12 与
        test_kb_rag 会如实报缺件, 这是 fail-closed, 不是测试坏了)

结果 (全部 exit 0)
  scripts/hypothesis_gate_tests.py      138/138 ALL PASS  (A–K 组)
  tests/test_paper_miner.py              27/27
  tests/test_kb_rag.py                   18/18
  tests/test_hybrid_miner.py             25/25
  tests/test_llm_evolve.py               19/19
  tests/test_r14_audit_fixes.py          18/18
  scripts/kb_source_meta.py --check      exit 0 (docs=485, evidence_eligible=173)
  scripts/kb_backfill_queue.py --verify  exit 0 (回填记录=0)
```

## 4. 输入与协议 SHA（sha256，实测）

**知识库语料（输入）** — 由 `data/kb_source_meta.json` 的逐篇 `document_sha256`
按 `doc\tsort` 排序聚合：

```text
KB_MANIFEST_SHA = 1268a45c8fd8c154b25fa4f11e03b9c22165317dbcd0035cb2bcc8b40facca45   (n_docs=485)
```

**协议（profiles）**

```text
dc97ee5861ead89a902a29c9b7a3560031a626c8d1ebfa4b615ee6bb9eea07c9  profiles/pku_certalpha/factor_lab_validation_protocol_v2.json
35f01e776a932556ddfae89b08a792834060014564d2c901aee4f0a3d42f98ba  profiles/pku_certalpha/factor_lab_validation_protocol_v1.json
a13d488819e88a65ba07fe39e5b4c0dccbe8497e68f0c26eaedaada1f74e9746  profiles/pku_certalpha/factor_lab_protocol_v1.json
e863cd05e586f6aa12b21ece24dbb7b0104c1c1925f7daffeca007b5c0362301  profiles/paper_flat_region/preregistration.json
3b84ac87bd7e0447ca6496ebb4c8695824c2ba9d5d5df7d267529abc4b296cbe  profiles/pku_certalpha/dl_protocol_v1.json
```

**依赖锁与打包元数据**

```text
b3fd98389504cb523f317477848f655637bb38eaeecd7e0d66f69a08f200844d  requirements.lock
121702dd024392292790f77598b9a52978c2b9930759cce0d23b9e9734317f6f  pyproject.toml
```

**运行时**：Python 3.12.13（`.venv`）、pandas 3.0.5、numpy 2.5.2。

## 5. 复跑命令（逐字可粘贴）

```bash
cd "/d/Quantity Finance/ai挖掘因子/certalpha"
PY="./.venv/Scripts/python.exe"
env -u PYTHONPATH -u PYTHONHOME "$PY" scripts/hypothesis_gate_tests.py      # 138/138
for t in test_paper_miner test_kb_rag test_hybrid_miner test_llm_evolve test_r14_audit_fixes; do
  env -u PYTHONPATH -u PYTHONHOME "$PY" "tests/$t.py"                       # 脚本型, 禁 pytest
done
env -u PYTHONPATH -u PYTHONHOME "$PY" scripts/kb_source_meta.py --check     # exit 0
```

## 6. 已知不入库项（如实声明）

- `certalpha_runs/**` 中的数据产物、`Temp/`、`data_wind/**`、`*.parquet`：运行产物，按 `.gitignore` 策略不入库；
  其中**文档类**（哨兵、说明）仍正常入库跟踪。
- `scripts/*.status`、`scripts/*.wd_reported`、`sha_round2.txt`：运行态/临时记录，本轮起明确 gitignore。
- 知识库语料（`data/`）在仓库外，以 `KB_MANIFEST_SHA` 钉身份，而非入库。
