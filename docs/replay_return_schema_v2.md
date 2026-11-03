# Replay 回收包 v2 验证层 Schema (R20-1)

## return MANIFEST (云端 collect 生成)
```json
{"schema": "replay-return-v6",
 "fold": 1,
 "batch_dir": "/gemini/code/retired_source_data/nested/batches/<64hex>",
 "zip": "replay_fold1_return_v6.zip",
 "n": 43,
 "files": [{"rel": "nested/batches/<64hex>/fold1/outer_result.json",
            "bytes": 1234, "sha256": "<64hex>"}]}
```
- `rel` 为包内相对路径（POSIX 分隔），全部必须位于 `nested/batches/<batch_hash>/` 子树内。
- 顶层键 `schema/fold/batch_dir/n/files` 必需；`files[].rel` 不重复。

## 路径安全门（任一违反 → 整包拒绝）
`..` 段、绝对路径、Windows 盘符、UNC、空名、symlink 成员、ZIP 重复成员、
manifest 外额外成员、声明缺失成员、bytes/SHA 与实件不符、CRC/解码损坏、
解压炸弹（>1MB 件 ratio>100、单件>256MB、总>4GB）。

## staging → canonical 原子发布
1. `extract_verified_to_staging()` 全部落到 `staging/<batch>-foldN-<ts>/`（不碰 canonical）。
2. `scan_conflicts()` 对比 canonical 现存件：任何冲突（同路径不同内容）→ 拒绝发布，canonical 零改动。
3. `publish_staging_atomically()` 仅当 0 冲突才移动；逐件 tmp+fsync+rename；同内容件幂等跳过。

## 证据矩阵（每折一份，JSON）
```json
{"fold": 1, "batch": "<64hex>", "return_zip_sha256": "...", "content_tree_sha256": "...",
 "checks": {
   "return_zip":      {"status":"PASS|FAIL","blocking":true,"sha256":"..."},
   "manifest":        {"status":"PASS|FAIL","blocking":true,"n_files":43},
   "protocol_manifest":{"status":"PASS|FAIL|ABSENT","blocking":...,"matches_batch":true,"protocol_hash":"..."},
   "score_once":      {"status":"PASS|FAIL|ABSENT","blocking":true,"authorized_events":1,"scored_events":1,"result_hash_match":true,"source":"package|cloud_original_external"},
   "source_snapshot": {"status":"PASS|FAIL|ABSENT","blocking":false,"content_tree_sha256":"...","members":510},
   "fold_summary":    {"status":"PASS|FAIL","blocking":true,"cross_consistent_with_outer":true},
   "environment":     {"status":"PASS|ABSENT_AT_SOURCE","blocking":false},
   "data_manifest":   {"status":"PASS|ABSENT_AT_SOURCE","blocking":false},
   "launch_receipt":  {"status":"ABSENT_AT_SOURCE","blocking":false}},
 "problems": ["..."],
 "provenance_status": "COMPLETE|INCOMPLETE",
 "numerical_replay": {"status":"MATCH|DIVERGED|UNAVAILABLE","diffs":[...]}}
```

## 状态语义（禁止坍缩为单一布尔）
- `PROVENANCE_COMPLETE` — 批次级原件（protocol_manifest 自哈希命中、score_once 绑定 outer_result 字节哈希）齐且过门。
- `NUMERICAL_REPLAY_MATCH / DIVERGED` — 与旧批 outer_result 逐位对比（final_score+胜出臂+families+refit 预测哈希）。
- `POLICY P4_REPLAY_ACCEPTED_EVIDENCE_LEVEL / R20_NUMERICAL_REPLAY_DIVERGED / PROVENANCE_INCOMPLETE` — 组合判词。
- launch_receipt 永久缺失 = 披露 gap（ABSENT_AT_SOURCE，非阻断项）。

## 三折台账门 (verify_snapshot_ledger_strict)
空台账/缺折/非64hex/树哈希互异 → FAIL；三折完整且 content_tree 同值 → PASS。
