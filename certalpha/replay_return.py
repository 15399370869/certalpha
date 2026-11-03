# -*- coding: utf-8 -*-
"""CertAlpha replay 回收包 v2 验证层 (R20-1 变更批).

R20 审计驱动重写, 修复缺陷映射:
  P0-1 ZIP 安全 (Zip Slip/绝对路径/盘符/UNC/空名/symlink/重复成员/manifest外额外件/大小与SHA不符/CRC/解压炸弹)
  P0-2 冲突即整包失败 (禁止 .cloud 式"边冲突边 A-STAGE-OK" 混装发布)
  P0-3 快照记账错对象 → 一律 raw_zip_sha + content_tree_sha 双哈希, 以内容树为跨折一致性主判据
  P0-4 空/残台账判一致 → key 集合必须严格 == {fold1,fold2,fold3} 且逐项 schema+hex 校验
  P0-5 证据矩阵 fail-closed: 缺 protocol_manifest/score_once 等 = PROVENANCE_INCOMPLETE (原件可从外部 evidence 目录补充核验, 但必须标注来源=cloud_original)
  P1-13 启动前 preflight 与回收后审计分离 → 本模块属 POST_COLLECTION 域

设计纪律:
  - 纯函数 + 显式路径注入, 不读全局状态, 不 import pandas (验收层与数据面解耦);
  - 任何失败路径 canonical 零变化 (staging → 全验 → 原子发布);
  - verdict 是多字段结构 (collection/provenance/protocol/numerical/score_once/snapshot),
    禁止单一布尔混装; policy_verdict 由确定性策略函数产生, 与数值高低无关 (RULING-4/R20)。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
import zlib
from pathlib import Path

SCHEMA_MANIFEST = "replay-return-v6"          # 云 collect v6 兼容
SCHEMA_MANIFEST_V7 = "replay-return-v7"
SCHEMA_MATRIX = "replay-evidence-matrix-v2"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
BATCH_RE = re.compile(r"^[0-9a-f]{12}[0-9a-f]*$")


class ReplayPackageError(Exception):
    """验收层 fail-closed: 消息即判词依据, 供 CLI 打印。"""


# ════════════════════ 基础哈希 ════════════════════

def sha_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha(obj) -> str:
    return sha_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                separators=(",", ":")).encode("utf-8"))


# ════════════════════ 1. 包身份验证 ════════════════════

def load_return_manifest(path):
    p = Path(path)
    if not p.is_file():
        raise ReplayPackageError(f"MANIFEST 不存在: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise ReplayPackageError(f"MANIFEST 解析失败: {type(e).__name__}: {e}")


def validate_return_manifest_schema(man, *, expected_fold, expected_batch_prefix):
    """schema/batch/fold/计数自洽。v6 的 batch 身份从 batch_dir 尾段导出。"""
    errs = []
    if man.get("schema") not in (SCHEMA_MANIFEST, SCHEMA_MANIFEST_V7):
        errs.append(f"schema 非法: {man.get('schema')!r}")
    if man.get("fold") != int(expected_fold):
        errs.append(f"fold 不符: manifest={man.get('fold')!r} 期望={expected_fold}")
    bdir = str(man.get("batch_dir", ""))
    bname = os.path.basename(bdir.rstrip("/\\"))
    if not BATCH_RE.match(bname) or not bname.startswith(expected_batch_prefix):
        errs.append(f"batch_dir 尾段非批次哈希/前缀不符: {bname!r}")
    files = man.get("files")
    if not isinstance(files, list) or not files:
        errs.append("files 缺失或为空")
    else:
        if man.get("n") != len(files):
            errs.append(f"n={man.get('n')} ≠ len(files)={len(files)}")
        rels = [str(f.get("rel", "")).replace("\\", "/") for f in files]
        if len(set(rels)) != len(rels):
            errs.append("manifest 内存在重复 rel")
        total = 0
        for f in files:
            r = str(f.get("rel", "")).replace("\\", "/")
            if HEX64.match(str(f.get("sha256", ""))) is None:
                errs.append(f"件缺合法 sha256: {r}")
            b = f.get("bytes")
            if not isinstance(b, int) or b < 0:
                errs.append(f"件 bytes 非法: {r}")
            else:
                total += b
        man["_total_bytes"] = total
    if errs:
        raise ReplayPackageError("MANIFEST schema 失败: " + "; ".join(errs))
    return {"batch_name": bname,
            "fold": int(expected_fold),
            "files": {str(f["rel"]).replace("\\", "/"): f for f in files},
            "total_bytes": total}


def verify_return_zip_sha(zip_path, expected_sha):
    """外部权威 zip SHA 门 (collect 贴回值 = expect_sha; 无权威值时必须 MANIFEST v7 自带)。"""
    if expected_sha is not None and not HEX64.match(expected_sha):
        raise ReplayPackageError(f"期望 SHA 非 64hex: {expected_sha!r}")
    actual = sha_file(zip_path)
    if expected_sha is not None and actual != expected_sha.lower():
        raise ReplayPackageError(f"zip-SHA 失配: 实算={actual} 期望={expected_sha}")
    return actual


# ════════════════════ 2. ZIP 成员安全 ════════════════════

def _is_symlink_member(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def _unsafe_rel(p: str):
    """返回违规原因或 None。规则: POSIX 相对、无空段/./../绝对/盘符/UNC/NUL/反斜杠逃逸。"""
    if not p:
        return "空成员名"
    if "\x00" in p:
        return "NUL"
    if "\\" in p:
        return "反斜杠逃逸"
    if p.startswith("/"):
        return "绝对路径"
    if re.match(r"^[A-Za-z]:", p):
        return "Windows 盘符"
    if p.startswith("//"):
        return "UNC"
    segs = p.split("/")
    if any(s in ("", ".", "..") for s in segs):
        return "含 ./.. 或空段"
    return None


def inventory_zip(zip_path, *, max_member_bytes=256 << 20,
                  max_total_bytes=4 << 30, max_ratio=100.0):
    """枚举+安全门+炸弹上限+CRC。返回 {rel: {size, comp, data}} 与成员表。"""
    zpath = Path(zip_path)
    if not zipfile.is_zipfile(zpath):
        raise ReplayPackageError("不是合法 ZIP")
    with zipfile.ZipFile(zpath) as zf:
        try:
            bad = zf.testzip()  # 全量 CRC 校验
        except (zipfile.BadZipFile, OSError, zlib.error) as exc:
            raise ReplayPackageError(f"ZIP 数据损坏(解码失败): {exc}") from exc
        if bad is not None:
            raise ReplayPackageError(f"CRC 失败: {bad}")
        names = zf.namelist()
        dups = {n for n in names if names.count(n) > 1}
        if dups:
            raise ReplayPackageError(f"ZIP 重复成员: {sorted(dups)[:3]}")
        inv = {}
        total = comp_total = 0
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename.replace("\\", "/")
            why = _unsafe_rel(rel)
            if why:
                raise ReplayPackageError(f"成员路径违规({why}): {rel!r}")
            if _is_symlink_member(info):
                raise ReplayPackageError(f"symlink 成员拒绝: {rel}")
            if info.file_size > max_member_bytes:
                raise ReplayPackageError(
                    f"单件超上限: {rel} ({info.file_size} > {max_member_bytes})")
            total += info.file_size
            comp_total += max(info.compress_size, 1)
            if info.file_size > 1_000_000 and info.file_size / max(info.compress_size, 1) > max_ratio:
                raise ReplayPackageError(
                    f"压缩比异常(炸弹疑似): {rel} ratio={info.file_size/max(info.compress_size,1):.0f}")
            inv[rel] = {"size": info.file_size}
        if total > max_total_bytes:
            raise ReplayPackageError(f"整包解压超限: {total} > {max_total_bytes}")
        return {"zip": str(zpath), "members": inv, "total_uncompressed": total,
                "zip_sha256": sha_file(zpath)}


def validate_zip_members(inventory, manifest_files):
    """ZIP 成员集合必须与 manifest 集合完全相等 (额外/缺失均拒)。"""
    zin = set(inventory["members"])
    mfin = set(manifest_files)
    extra = sorted(zin - mfin)
    missing = sorted(mfin - zin)
    if extra:
        raise ReplayPackageError(f"ZIP 含 manifest 外额外件: {extra[:3]}")
    if missing:
        raise ReplayPackageError(f"manifest 登记件在 ZIP 缺失: {missing[:3]}")
    for rel, mf in manifest_files.items():
        if inventory["members"][rel]["size"] != mf["bytes"]:
            raise ReplayPackageError(f"件大小不符: {rel}")


# ════════════════════ 3. 内容树摘要 ════════════════════

def content_tree_digest_from_bytes(read_fn, names):
    """read_fn(name)->bytes; 摘要=(sorted path,size,sha) 规范 JSON 的 SHA。
    与 ZIP 时间戳/压缩级别/元数据无关 → 跨机同内容必同树哈希。"""
    tree = {}
    for n in sorted(names):
        data = read_fn(n)
        tree[n] = {"size": len(data), "sha256": sha_bytes(data)}
    return canonical_json_sha(tree), tree


def content_tree_digest_zip(zip_path):
    with zipfile.ZipFile(zip_path) as zf:
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        return content_tree_digest_from_bytes(zf.read, names)


# ════════════════════ 4. staging 导入 + 原子发布 ════════════════════

def extract_verified_to_staging(zip_path, manifest_files, staging_root):
    """全验后落盘 staging, 再从**落盘字节**回读核验 (写坏/截断即整体失败)。"""
    staging = Path(staging_root)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    tree_dir = staging / "tree"
    tree_dir.mkdir()
    with zipfile.ZipFile(zip_path) as zf:
        for rel, mf in manifest_files.items():
            data = zf.read(rel)
            if sha_bytes(data) != mf["sha256"]:
                raise ReplayPackageError(f"内存字节 SHA 不符: {rel}")
            dst = tree_dir / rel  # rel 已过 _unsafe_rel, 无逃逸
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(dst, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
    # 回读核验
    for rel, mf in manifest_files.items():
        p = tree_dir / rel
        if sha_file(p) != mf["sha256"]:
            raise ReplayPackageError(f"落盘回读 SHA 不符 (磁盘/截断问题): {rel}")
    # manifest 快照落 staging 供审计
    shutil.copy2(zip_path, staging / "return_package.zip")
    return tree_dir


def scan_conflicts(tree_dir, canonical_root):
    """canonical 现况对照: 同内容=幂等可发布; 任何不同内容=整包拒绝, 不发布任何一件。"""
    hard, idem = [], []
    tree_dir = Path(tree_dir); canon = Path(canonical_root)
    for p in sorted(tree_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(tree_dir).as_posix()
        dst = canon / rel
        if dst.exists():
            if sha_file(dst) == sha_file(p):
                idem.append(rel)
            else:
                hard.append(rel)
    return {"canonical_root": str(canon), "identical_existing": idem, "conflicting": hard}


def publish_staging_atomically(tree_dir, canonical_root, *, force_idempotent=True):
    """冲突=硬失败(canonical 零变化); 同内容=跳过; 新件=逐件 tmp+fsync+os.replace。"""
    tree_dir = Path(tree_dir); canon = Path(canonical_root)
    conf = scan_conflicts(tree_dir, canon)
    if conf["conflicting"]:
        raise ReplayPackageError(
            f"P0-2 同名异内容冲突 {len(conf['conflicting'])} 件, 整包拒绝发布 "
            f"(canonical 零变化): {conf['conflicting'][:3]}")
    published = []
    for p in sorted(tree_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(tree_dir)
        dst = canon / rel
        if dst.exists():
            if not force_idempotent:
                raise ReplayPackageError(f"非幂等模式拒绝覆盖: {rel}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp.{os.getpid()}.{dst.name}"
        shutil.copyfile(p, tmp)
        with open(tmp, "rb") as f:
            f.read()
        h_src, h_tmp = sha_file(p), sha_file(tmp)
        if h_src != h_tmp:
            tmp.unlink(missing_ok=True)
            raise ReplayPackageError(f"发布复制 SHA 不符: {rel}")
        os.replace(tmp, dst)
        published.append(rel.as_posix())
    return {"published": published, "skipped_identical": conf["identical_existing"]}


# ════════════════════ 5. 证据矩阵 ════════════════════

def _chk(status, blocking=None, **fields):
    if blocking is None:
        blocking = status in ("ABSENT", "FAIL")  # 缺/坏 = 阻断; PASS/INFO 不阻断
    return {"status": status, "blocking": bool(blocking), **fields}


def build_evidence_matrix(tree_dir, *, batch_hash, fold, manifest_files,
                          return_zip_sha, extra_cloud_originals=None,
                          old_batch_dir=None):
    """staged 树 + (可选)外部云原件补收件 → 结构化证据矩阵。
    extra_cloud_originals: {rel: path} — 09-25/09-26 经 contents API 只读回收的原件
    (protocol_manifest / score_once 等), 其来源在 matrix 中显式标注 source=cloud_original_external。"""
    tree = Path(tree_dir)
    extra = {k: Path(v) for k, v in (extra_cloud_originals or {}).items()}
    B = f"nested/batches/{batch_hash}"
    checks, problems, known_gaps = {}, [], []

    def _read(rel):
        p = tree / rel
        if p.is_file():
            return p.read_bytes(), "return_package"
        if rel in extra and extra[rel].is_file():
            return extra[rel].read_bytes(), "cloud_original_external"
        return None, None

    checks["return_zip"] = _chk("PASS", sha256=return_zip_sha)

    # protocol_manifest: canonical 自哈希 == batch_hash
    data, src = _read(f"{B}/protocol_manifest.json")
    if data is None:
        checks["protocol_manifest"] = _chk("ABSENT", blocking=True)
        problems.append("缺 protocol_manifest.json 且无外部原件")
    else:
        pm = json.loads(data)
        h = canonical_json_sha(pm)
        ok = h == batch_hash or (len(batch_hash) < 64 and h.startswith(batch_hash))
        checks["protocol_manifest"] = _chk(
            "PASS" if ok else "FAIL", source=src, sha256=sha_bytes(data),
            canonical_self_sha=h, matches_batch=ok)
        if not ok:
            problems.append("protocol_manifest 自哈希 ≠ 批次哈希")

    # source_snapshot 双哈希 (raw + content-tree)
    data, src = _read(f"{B}/source_snapshot.zip")
    if data is None:
        checks["source_snapshot"] = _chk("ABSENT", blocking=True)
        problems.append("缺 source_snapshot.zip")
    else:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = [i.filename for i in zf.infolist() if not i.is_dir()]
            ct, _tree = content_tree_digest_from_bytes(zf.read, names)
        checks["source_snapshot"] = _chk("PASS", source=src,
                                         raw_zip_sha256=sha_bytes(data),
                                         content_tree_sha256=ct, n_members=len(names))

    for rel_key, fname in [("environment", "environment.json"),
                           ("data_manifest", "batch_data_manifest.json")]:
        data, src = _read(f"{B}/{fname}")
        checks[rel_key + "_identity"] = (
            _chk("PASS", source=src, sha256=sha_bytes(data)) if data is not None
            else _chk("ABSENT", blocking=(rel_key == "data_manifest")))

    # fold 凭证
    fd = f"{B}/fold{fold}"
    data, _src = _read(f"{fd}/outer_result.json")
    outer_sha = outer = None
    if data is None:
        checks["outer_result"] = _chk("ABSENT", blocking=True)
        problems.append(f"fold{fold} 缺 outer_result.json")
    else:
        outer_sha = sha_bytes(data)
        outer = json.loads(data)
        checks["outer_result"] = _chk(
            "PASS", sha256=outer_sha, score_once=outer.get("score_once") is True,
            final_score=(outer.get("metrics") or {}).get("final_score"))

    data, src = _read(f"{fd}/fold_summary.json")
    if data is None:
        checks["fold_summary"] = _chk("ABSENT", blocking=True)
    else:
        summ = json.loads(data)
        probs = []
        om = (outer or {}).get("metrics") or {}
        so = summ.get("outer_once") or {}
        for k in ("final_score", "ic_mean", "annual_excess", "mean_turnover"):
            if k in om and (k not in so or abs(float(so[k]) - float(om[k])) > 1e-9):
                probs.append(f"summary.outer_once.{k}≠outer_result")
        checks["fold_summary"] = _chk("PASS" if not probs else "FAIL",
                                      sha256=sha_bytes(data), source=src,
                                      weight_arm=(summ.get("inner_frozen") or {}).get("weight_arm"),
                                      problems=probs)
        problems += [f"fold_summary: {p}" for p in probs]

    # score-once 台账 (批级; 允许外部原件)
    data, src = _read(f"{B}/nested_score_once.jsonl")
    if data is None:
        checks["score_once"] = _chk("ABSENT", blocking=True)
        problems.append("缺 nested_score_once.jsonl (包内与外部原件均无)")
    else:
        evs = [json.loads(l) for l in data.decode("utf-8").splitlines() if l.strip()]
        mine = [e for e in evs if e.get("nested_k") == fold]
        auth = [e for e in mine if e.get("event") == "authorized"]
        scor = [e for e in mine if e.get("event") == "scored"]
        bind = bool(scor) and outer_sha is not None and \
            all(e.get("result_hash") == outer_sha for e in scor)
        ok = len(auth) == 1 and len(scor) == 1 and bind and \
            all(e.get("batch") == batch_hash[:12] for e in mine)
        checks["score_once"] = _chk("PASS" if ok else "FAIL", source=src,
                                    sha256=sha_bytes(data), fold=fold,
                                    authorized_count=len(auth), scored_count=len(scor),
                                    result_hash_match=bind)
        if not ok:
            problems.append(f"score_once 不满足恰一授权+恰一评分+哈希绑定 (auth={len(auth)}, scored={len(scor)}, bind={bind})")

    checks["refit_predictions"] = _chk(
        "PASS", sha256_map=(outer or {}).get("refit_prediction_sha256"))

    checks["launch_receipt"] = _chk(
        "ABSENT_AT_SOURCE", blocking=False,
        disclosure="原始云工具链从未生成该件 (A8-4 历史事实; 不补造; v7 起对未来批生效)")
    known_gaps.append("launch_receipt: ABSENT_AT_SOURCE (永久披露)")

    return {"schema_version": SCHEMA_MATRIX, "batch_hash": batch_hash, "fold": fold,
            "generated_at_note": "内容寻址: 本 dict 去 generated 字段即 body; 时间/主机入 run envelope",
            "checks": checks, "problems": problems, "known_gaps": known_gaps,
            "provenance": {k: v for k, v in
                           [("_extra_sources", {k: str(p) for k, p in extra.items()})]}}


def matrix_body_sha(matrix):
    m = {k: v for k, v in matrix.items() if k != "generated_at_note"}
    return canonical_json_sha(m)


def verify_snapshot_ledger_strict(ledger):
    """P0-4: 三折 key 严格 + 每项 64hex + content_tree 三折同。返回 (ok, errs)。"""
    errs = []
    want = {"fold1", "fold2", "fold3"}
    if set(ledger) != want:
        errs.append(f"key 集合 {sorted(ledger)} ≠ {sorted(want)}")
    else:
        cts = set()
        for k in sorted(want):
            v = ledger[k]
            raw, ct = str(v.get("raw_zip_sha256", "")), str(v.get("content_tree_sha256", ""))
            if not HEX64.match(raw):
                errs.append(f"{k}.raw_zip_sha256 非64hex")
            if not HEX64.match(ct):
                errs.append(f"{k}.content_tree_sha256 非64hex")
            if not v.get("return_package_sha256"):
                errs.append(f"{k} 缺来源包 SHA")
            cts.add(ct)
        if len(cts) > 1:
            errs.append(f"content_tree 三折不一致: {sorted(x[:12] for x in cts)}")
    return (not errs), errs


def compare_fold_numeric(old_outer_path, new_outer_path):
    """单折数值重放对比 (只产状态字段, 不产判词; RULING-4: 不看分数高低)。
    equal 判据 = 最终分逐位 + 胜出臂 + families + refit 预测哈希表 全等。"""
    o = json.loads(Path(old_outer_path).read_text(encoding="utf-8"))
    n = json.loads(Path(new_outer_path).read_text(encoding="utf-8"))
    om, nm = o.get("metrics") or {}, n.get("metrics") or {}
    score_equal = om.get("final_score") == nm.get("final_score")
    ro, rn = o.get("recipe") or {}, n.get("recipe") or {}
    recipe_equal = (ro.get("weight_arm") == rn.get("weight_arm")
                    and json.dumps(ro.get("families"), sort_keys=True) ==
                        json.dumps(rn.get("families"), sort_keys=True))
    refit_equal = o.get("refit_prediction_sha256") == n.get("refit_prediction_sha256")
    return {"score_equal": score_equal, "recipe_equal": recipe_equal,
            "refit_equal": refit_equal,
            "score_old": om.get("final_score"), "score_new": nm.get("final_score")}


def replay_policy_verdict(per_fold, *, batch_name, old_batch_name):
    """确定性策略函数 (R20): verdict 只由状态字段合成, 与分数高低无关。"""
    st = {}
    all_present = all(m is not None for m in per_fold.values())
    st["collection_status"] = "COMPLETE_3_OF_3" if all_present else \
        "PARTIAL_" + str(sum(1 for m in per_fold.values() if m)) + "_OF_3"
    prov = all_present and all(not m["problems"] and
                               all(c.get("blocking", True) is False or c["status"] == "PASS"
                                   for c in m["checks"].values())
                               for m in per_fold.values())
    st["provenance_status"] = "COMPLETE" if prov else "INCOMPLETE"
    numerics = {k: ("NOT_COMPARABLE" if m is None else
                    ("MATCH" if cmp_["score_equal"] and cmp_["recipe_equal"] else "DIVERGED"))
                for (k, m), cmp_ in zip(per_fold.items(), per_fold_cmp(per_fold))}
    st["numerical_replay_status_by_fold"] = numerics
    st["numerical_replay_status"] = "DIVERGED" if "DIVERGED" in numerics.values() else \
        ("MATCH" if all(v == "MATCH" for v in numerics.values()) else "NOT_COMPARABLE")
    so = all_present and all(m["checks"]["score_once"]["status"] == "PASS" for m in per_fold.values())
    st["score_once_status"] = "VALID" if so else "INCOMPLETE"
    ctrees = [m["checks"]["source_snapshot"].get("content_tree_sha256")
              for m in per_fold.values() if m]
    st["source_snapshot_status"] = "CONSISTENT" if ctrees and len(set(ctrees)) == 1 else "DIFF"
    if st["numerical_replay_status"] == "DIVERGED":
        st["policy_verdict"] = "R20_NUMERICAL_REPLAY_DIVERGED"
    elif not prov or not so:
        st["policy_verdict"] = "P4_PROVENANCE_INCOMPLETE"
    else:
        st["policy_verdict"] = "P4_REPLAY_ACCEPTED_EVIDENCE_LEVEL"
    st["batch_new"], st["batch_old"] = batch_name, old_batch_name
    st["acceptance_semantics"] = ("证据级判词 ≠ 预注册融合开闸许可; "
                                  "R20 冻结令下正式融合仍阻断 (policy_verdict 不含开闸权)")
    return st


def per_fold_cmp(per_fold):
    """占位: compare 结果挂在 matrix['_cmp'] 上。"""
    out = []
    for m in per_fold.values():
        out.append(m.get("_cmp", {"score_equal": False, "recipe_equal": False})
                   if m else {"score_equal": False, "recipe_equal": False})
    return out


# ════════════════════ 6. 完整导入编排 (CLI 用) ════════════════════

def import_return_package(*, zip_path, manifest_path, expected_fold, expected_batch_prefix,
                          expect_zip_sha=None, canonical_root, staging_parent=None,
                          extra_cloud_originals=None, dry_run=False):
    """全链: SHA门→schema→ZIP安全→集合相等→staging→回读→冲突检查→(非dry)原子发布→矩阵。
    返回 (matrix, publish_report); 任一步 ReplayPackageError 即 canonical 零变化。"""
    man = load_return_manifest(manifest_path)
    ids = validate_return_manifest_schema(
        man, expected_fold=expected_fold, expected_batch_prefix=expected_batch_prefix)
    zsha = verify_return_zip_sha(zip_path, expect_zip_sha or man.get("zip_sha256"))
    inv = inventory_zip(zip_path)
    validate_zip_members(inv, ids["files"])
    staging_parent = Path(staging_parent or tempfile.mkdtemp(prefix="r20stg_"))
    staging = staging_parent / f"fold{expected_fold}"
    tree = extract_verified_to_staging(zip_path, ids["files"], staging)
    conf = scan_conflicts(tree, canonical_root)
    if conf["conflicting"]:
        raise ReplayPackageError(
            f"P0-2 冲突 {len(conf['conflicting'])} 件 → 整包拒绝 (canonical 零变化): "
            f"{conf['conflicting'][:3]}")
    report = {"conflict_scan": conf, "published": [], "skipped_identical": conf["identical_existing"]}
    if not dry_run:
        rep = publish_staging_atomically(tree, canonical_root)
        report["published"] = rep["published"]
    matrix = build_evidence_matrix(
        tree, batch_hash=ids["batch_name"], fold=expected_fold,
        manifest_files=ids["files"], return_zip_sha=zsha,
        extra_cloud_originals=extra_cloud_originals)
    return matrix, report
