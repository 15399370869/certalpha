# A8-4 legacy snapshot ledger 迁移审批单 v1.0

状态: **PENDING-USER-RULING**（2026-09-26 助手按 R23 计划线 A 起草；四条件任一未勾 → 只到 candidate，禁 apply）

批: e715258b448f（A8-4 replay-cert 批，v6 工具产物，无 launch_receipt 原件）
账本: `retired_source_data/nested/batches/e715258b448f/snapshot_sha_ledger.json`
账本现值 SHA256 = `ccd7e2884dd0c1199f859fee2e7e62d5d0e4d0ce5aac6c6cb6f3ad8a6158088c`
（仅 fold1/fold3 两行，字段 `sha256` = raw ZIP 语义，无 content_tree = legacy）

## 条件 1 — 三份 source evidence matrix 路径 + 外部 SHA

外部绑定值 = R20 archive **INDEX.json 文件 SHA**（已冻结于 STATE.numerical_evidence_freeze，
权威通道 = sha256sum 现场打印→人肉誊录→R23-B 节落档；INDEX 本体永不改写）：

    5ff9fabd5c8ac35117c14840b0889099386ad2ea5610e19b18aa4e7f72f2ad07

INDEX.files 注册的三份矩阵 64 位值（逐字节复制自现场读取）：

| fold | 路径 | sha256 |
| --- | --- | --- |
| 1 | `retired_source_data\replay_archive\e715258b448f\EVIDENCE_MATRIX_fold1.json` | `7db3973c3d7f01a852b1289b44871b68f86a81ff7d37ffe198b68658aae96a63` |
| 2 | `...\EVIDENCE_MATRIX_fold2.json` | `b49f4f7627fad060fbf369bca460c3a8a313a871d2bd83dff4c00a0657408462` |
| 3 | `...\EVIDENCE_MATRIX_fold3.json` | `7c6e80ffa7c5b799595d1cf1450ef406def17f6a0e02417d40341970d7830b5e` |

批准条件 1: ☐（勾选 = 认可 INDEX 为三份矩阵的单一 hash-bound 载体，且认可上述 64 位值）

## 条件 2 — 三份原始 snapshot ZIP 路径 + SHA + 返回包锚

快照原件（2026-09-26 现场 sha256sum/zipfile 双通道实证；三件 member 级 510 条一致、
内容树 records-json-v1 = `beb55a6f…b5d2` 全等，`e543f3…` 版 = fold1 真原件、`2a7024…` 版 = fold2/3 原件）：

| fold | 原件路径（实测在位件） | raw sha256 | bytes |
| --- | --- | --- | --- |
| 1 | `retired_source_data\nested\batches\e715258b448f\source_snapshot.zip.cloud` | `e543f3ce60c36f4f2113cfea5c977611df894557559993ddd9b3377b1ea62bdb` | 1,288,766 |
| 2 | `retired_source_data\nested\batches\_misplaced_publish_fold2_待清理\batches\e715258b448f\source_snapshot.zip` | `2a7024aecd3cec809d006077f30bcc9ef6b7595baffaecca10109573397d017f` | 1,288,766 |
| 3 | `retired_source_data\nested\batches\e715258b448f\source_snapshot.zip`（与 `replay_fold3_return_v6.true.zip` 内嵌件同 SHA 双证） | `2a7024aecd3cec809d006077f30bcc9ef6b7595baffaecca10109573397d017f` | 1,288,766 |

返回包锚（REPLAY_BATCH_SUMMARY.json，43 成员；fold1/fold3 已现场对上 `.true.zip`，
**fold2 返回包原件不在位**——其 raw_zip 已录于 fold2 矩阵，仅快照件经误建目录保住了原件）：

| fold | return zip sha256 | bytes |
| --- | --- | --- |
| 1 | `1725ce837169f524d9c66b0f7837e237b5b71acf134e3ac176c79e077e65d4d7` | 159,825,565 |
| 2 | `818da026b9a9e0ed118f87afe986d22bdbd213f98ac7856db4fd50f1266fffea` | 219,110,750 |
| 3 | `3ab8f2cc8abbd2b77fb6d569b95fdc8bf3bdd23c442dd1896128ece971cdedea` | 274,159,646 |

⚠ 须用户单独裁定的语义点：canonical 账本 fold1 行现值 `2a7024…` ≠ fold1 原件 `e543f3…`
（510 条 member 相同，ZIP 字节不同——R20 期"从错误机器取错版"遗留）。迁移采用**原件语义**：
fold1 行 `sha256` = `e543f3…`，旧值以 `previous_legacy_sha256` 保留披露。
批准条件 2（含 fold1 采用原件 `e543f3…`）: ☐

## 条件 3 — launch_receipt 缺失豁免（仅限 A8-4）

原文: 「legacy v6 缺 launch_receipt 的迁移豁免**仅适用 A8-4 单批**（该原件在 v6 时代从未
存在，R20 审计永久披露）；**不外溢任何未来批**——未来批返回缺 `launch_receipt.json`
= attest/publish 直接拒，v7 工具硬门维持。」

批准条件 3: ☐

## 条件 4 — 一次性整账本替换 + 禁止逐折补录

原文: 「迁移必须以单个 CAS 事务一次性替换整账本：expected = `ccd7e288…`（上方账本现值），
candidate = fold1/fold2/fold3 三行 v2 语义 + migration_record；CAS 失配即停，禁止重试覆盖。
**禁止**任何逐折补录/分次合账；`publication.lock` 或孤儿 `.tmp-*` 残留 = 拒绝迁移。」

批准条件 4: ☐

## apply 边界（本单永不自动生效）

- 本单批准 + 脚本产出 candidate 后，**仍不 apply**。apply 需要用户另行显式授权令
  （指明 candidate 文件 SHA + MIGRATION_PLAN SHA 两个值）。
- 迁移不翻案：fold1 DIVERGED 判词维持，融合冻结维持（线 D g16/g19 已固化）。
- 迁移后动作序：重跑 `retired_source_replay_verify.py evidence`（要求 snapshot=PASS、
  integrity 仅剩 launch_receipt ABSENT_AT_SOURCE 永久缺口 + DIVERGED 状态不变），
  再重跑 preflight v2（g16 预期 GREEN）。

用户签署行: ____________________  日期: ____________
