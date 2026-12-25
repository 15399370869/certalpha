"""Read-only replay evidence matrix and R20 policy evaluation."""
from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from .run_identity import canonical_json_sha256

_HEX64 = set("0123456789abcdef")
_PERMANENT_GAP_ALLOWLIST = {"launch_receipt.json"}


class ReplayEvidenceError(ValueError):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayEvidenceError(f"cannot parse {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ReplayEvidenceError(f"JSON root is not an object: {path}")
    return obj


def _events(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ReplayEvidenceError(f"cannot read {path}: {exc}") from exc
    for no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReplayEvidenceError(f"bad JSONL line {no} in {path}") from exc
        if not isinstance(row, dict):
            raise ReplayEvidenceError(f"non-object JSONL line {no} in {path}")
        out.append(row)
    return out


@dataclass
class Check:
    status: str
    notes: list[str] = field(default_factory=list)


@dataclass
class FoldEvidence:
    fold: int
    collection: Check
    provenance: Check
    protocol: Check
    score_once: Check
    snapshot: Check
    numerical_replay: Check
    result_sha256: str | None = None


@dataclass
class EvidenceMatrix:
    schema: str
    batch_directory: str
    protocol_sha256: str | None
    protocol_short_id: str | None
    collection: Check
    provenance: Check
    protocol: Check
    score_once: Check
    snapshot: Check
    numerical_replay: Check
    evidence_integrity_gate: bool
    policy_verdict: str
    folds: list[FoldEvidence]
    permanent_gaps: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NumericalEvidence:
    schema: str
    protocol_sha256: str
    evidence_sha256: str
    statuses: dict[int, str]


def load_numerical_evidence(path: Path, expected_sha256: str) -> NumericalEvidence:
    """Load numerical outcomes only when bound to an out-of-band file SHA.

    Every fold record must also bind a local evidence artifact by SHA.  A CLI
    assertion alone is never numerical evidence.
    """
    path = Path(path)
    expected = str(expected_sha256).lower()
    if len(expected) != 64 or any(ch not in _HEX64 for ch in expected):
        raise ReplayEvidenceError("out-of-band numerical evidence SHA must be 64 lowercase hex")
    got = _sha(path)
    if got != expected:
        raise ReplayEvidenceError("numerical evidence file SHA mismatch")
    obj = _json(path)
    if obj.get("schema") != "replay-numerical-evidence-v1":
        raise ReplayEvidenceError("unsupported numerical evidence schema")
    protocol = str(obj.get("protocol_sha256", ""))
    if len(protocol) != 64 or any(ch not in _HEX64 for ch in protocol):
        raise ReplayEvidenceError("numerical evidence protocol SHA is invalid")
    rows = obj.get("folds")
    if not isinstance(rows, Mapping) or not rows:
        raise ReplayEvidenceError("numerical evidence folds missing/empty")
    statuses: dict[int, str] = {}
    base = path.resolve().parent
    for raw_fold, row in rows.items():
        try:
            fold = int(raw_fold)
        except (TypeError, ValueError) as exc:
            raise ReplayEvidenceError(f"invalid numerical evidence fold: {raw_fold}") from exc
        if fold not in (1, 2, 3) or not isinstance(row, Mapping):
            raise ReplayEvidenceError(f"invalid numerical evidence row: fold{fold}")
        status = str(row.get("status", "")).upper()
        if status not in {"BITWISE_MATCH", "DIVERGED"}:
            raise ReplayEvidenceError(f"invalid numerical status for fold{fold}: {status}")
        raw_rel = str(row.get("artifact", ""))
        rel = Path(raw_rel)
        if (not raw_rel or "\x00" in raw_rel or ":" in raw_rel
                or rel.is_absolute() or ".." in rel.parts):
            raise ReplayEvidenceError(f"unsafe numerical artifact path for fold{fold}")
        artifact = (base / rel).resolve()
        if not artifact.is_relative_to(base) or not artifact.is_file() or artifact.is_symlink():
            raise ReplayEvidenceError(f"numerical artifact missing/unsafe for fold{fold}")
        want = str(row.get("artifact_sha256", "")).lower()
        if len(want) != 64 or _sha(artifact) != want:
            raise ReplayEvidenceError(f"numerical artifact SHA mismatch for fold{fold}")
        statuses[fold] = status
    return NumericalEvidence(
        schema="replay-numerical-evidence-v1", protocol_sha256=protocol,
        evidence_sha256=got, statuses=statuses,
    )


def load_r20_archive_numerical_evidence(
    index_path: Path, expected_index_sha256: str, protocol_sha256: str
) -> NumericalEvidence:
    """Verify the immutable R20 archive index, matrices, and verdict as one set."""
    index_path = Path(index_path)
    expected = str(expected_index_sha256).lower()
    if len(expected) != 64 or any(ch not in _HEX64 for ch in expected):
        raise ReplayEvidenceError("out-of-band R20 archive index SHA must be 64 lowercase hex")
    got = _sha(index_path)
    if got != expected:
        raise ReplayEvidenceError("R20 archive index SHA mismatch")
    index = _json(index_path)
    if index.get("schema") != "r20-replay-archive-index-v1":
        raise ReplayEvidenceError("unsupported R20 archive index schema")
    if str(index.get("batch")) != protocol_sha256[:12]:
        raise ReplayEvidenceError("R20 archive batch does not match protocol")
    files = index.get("files")
    if not isinstance(files, Mapping):
        raise ReplayEvidenceError("R20 archive file registry missing")
    base = index_path.resolve().parent
    required = {"REPLAY_R20_VERDICT.json",
                *(f"EVIDENCE_MATRIX_fold{k}.json" for k in (1, 2, 3))}
    if not required.issubset(files):
        raise ReplayEvidenceError("R20 archive is missing verdict or fold matrices")
    for name, meta in files.items():
        rel = Path(str(name))
        if rel.is_absolute() or len(rel.parts) != 1 or ".." in rel.parts:
            raise ReplayEvidenceError(f"unsafe R20 archive member: {name}")
        if not isinstance(meta, Mapping):
            raise ReplayEvidenceError(f"invalid R20 archive registry row: {name}")
        p = (base / rel).resolve()
        if not p.is_relative_to(base) or not p.is_file() or p.is_symlink():
            raise ReplayEvidenceError(f"R20 archive member missing/unsafe: {name}")
        if p.stat().st_size != int(meta.get("bytes", -1)) or _sha(p) != meta.get("sha256"):
            raise ReplayEvidenceError(f"R20 archive member hash/size mismatch: {name}")
    verdict = _json(base / "REPLAY_R20_VERDICT.json")
    if (verdict.get("schema") != "r20-replay-verdict-v1"
            or str(verdict.get("batch")) != protocol_sha256[:12]):
        raise ReplayEvidenceError("R20 verdict schema/batch mismatch")
    verdict_body = verdict.get("verdict") or {}
    if (verdict_body.get("collection_status") != "COMPLETE_3_OF_3"
            or verdict_body.get("score_once_status") != "VALID"
            or verdict_body.get("source_snapshot_status") != "CONSISTENT"):
        raise ReplayEvidenceError("R20 verdict prerequisite statuses are not complete")
    status_rows = verdict_body.get("numerical_replay_status_by_fold") or {}
    statuses: dict[int, str] = {}
    for fold in (1, 2, 3):
        matrix = _json(base / f"EVIDENCE_MATRIX_fold{fold}.json")
        body = matrix.get("matrix") or {}
        if (body.get("schema_version") != "replay-evidence-matrix-v2"
                or body.get("fold") != fold
                or str(body.get("batch_hash")) != protocol_sha256[:12]
                or body.get("problems")):
            raise ReplayEvidenceError(f"R20 fold{fold} evidence matrix is not clean/bound")
        raw = str(status_rows.get(str(fold), "")).upper()
        mapped = {"MATCH": "BITWISE_MATCH", "DIVERGED": "DIVERGED"}.get(raw)
        if not mapped:
            raise ReplayEvidenceError(f"R20 fold{fold} numerical status invalid: {raw}")
        statuses[fold] = mapped
    return NumericalEvidence(
        schema="r20-replay-archive-v1", protocol_sha256=protocol_sha256,
        evidence_sha256=got, statuses=statuses,
    )


def _status(notes: list[str], *, partial: bool = False) -> Check:
    return Check("PARTIAL" if partial and notes else ("FAIL" if notes else "PASS"), notes)


def _provenance_status(notes: list[str], permanent: list[str]) -> Check:
    hard = [x for x in notes if "ABSENT_AT_SOURCE" not in x]
    if hard:
        return Check("FAIL", hard)
    if permanent:
        return Check("PARTIAL", [f"{x}: ABSENT_AT_SOURCE" for x in permanent])
    return Check("PASS", [])


def _snapshot_status(notes: list[str]) -> Check:
    if not notes:
        return Check("PASS", [])
    hard_markers = ("mismatch", "invalid", "differ", "not an object",
                    "missing protocol code", "source_snapshot.zip missing")
    status = "FAIL" if any(any(mark in note for mark in hard_markers)
                           for note in notes) else "PARTIAL"
    return Check(status, notes)


def _snapshot_protocol_check(batch: Path, protocol: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    snap = batch / "source_snapshot.zip"
    if not snap.is_file():
        return ["source_snapshot.zip missing"]
    code = protocol.get("code")
    if not isinstance(code, Mapping) or not code:
        return ["protocol_manifest.code missing/empty"]
    try:
        with zipfile.ZipFile(snap) as zf:
            names = set(zf.namelist())
            for rel, want in sorted(code.items()):
                if rel not in names:
                    problems.append(f"snapshot missing protocol code file: {rel}")
                    continue
                got = hashlib.sha256(zf.read(rel)).hexdigest()
                if got != want:
                    problems.append(f"snapshot code hash mismatch: {rel}")
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        problems.append(f"source snapshot invalid: {type(exc).__name__}")
    return problems


def build_evidence_matrix(
    batch_directory: Path, *, folds: Iterable[int] = (1, 2, 3),
    absent_at_source: Iterable[str] = (),
    numerical_evidence: NumericalEvidence | None = None,
) -> EvidenceMatrix:
    """Inspect a batch without importing scoring code or reading label data."""
    batch = Path(batch_directory)
    fold_ids = tuple(int(x) for x in folds)
    permanent = sorted(set(absent_at_source))
    invalid_gaps = sorted(set(permanent) - _PERMANENT_GAP_ALLOWLIST)
    if invalid_gaps:
        raise ReplayEvidenceError(f"unsupported absent-at-source exemptions: {invalid_gaps}")
    numeric = dict(numerical_evidence.statuses) if numerical_evidence else {}

    required = ["protocol_manifest.json", "environment.json",
                "batch_data_manifest.json", "nested_score_once.jsonl",
                "source_snapshot.zip", "launch_receipt.json"]
    root_missing = [x for x in required if not (batch / x).is_file() and x not in permanent]
    provenance_notes = list(root_missing)
    for x in permanent:
        if (batch / x).exists():
            raise ReplayEvidenceError(f"cannot declare existing evidence absent at source: {x}")
        provenance_notes.append(f"{x}: ABSENT_AT_SOURCE")

    protocol: dict[str, Any] = {}
    protocol_hash: str | None = None
    protocol_notes: list[str] = []
    pm = batch / "protocol_manifest.json"
    if pm.is_file():
        try:
            protocol = _json(pm)
            protocol_hash = canonical_json_sha256(protocol)
            if batch.name != protocol_hash[:12]:
                protocol_notes.append(
                    f"directory id {batch.name} != protocol short id {protocol_hash[:12]}")
        except ReplayEvidenceError as exc:
            protocol_notes.append(str(exc))
    else:
        protocol_notes.append("protocol_manifest.json missing")
    if numerical_evidence and protocol_hash != numerical_evidence.protocol_sha256:
        protocol_notes.append("numerical evidence protocol SHA mismatch")

    env = batch / "environment.json"
    if env.is_file():
        try:
            e = _json(env)
            for key in ("python", "platform", "packages"):
                if not e.get(key):
                    provenance_notes.append(f"environment.{key} missing")
        except ReplayEvidenceError as exc:
            provenance_notes.append(str(exc))
    dm = batch / "batch_data_manifest.json"
    if dm.is_file():
        try:
            d = _json(dm)
            if protocol_hash and d.get("batch_hash") != protocol_hash:
                protocol_notes.append("batch_data_manifest.batch_hash != protocol sha256")
            if not isinstance(d.get("files"), list) or not d.get("files"):
                provenance_notes.append("batch_data_manifest.files missing/empty")
        except ReplayEvidenceError as exc:
            provenance_notes.append(str(exc))

    snapshot_notes = _snapshot_protocol_check(batch, protocol) if protocol else []
    ledger: dict[str, Any] = {}
    sp = batch / "snapshot_sha_ledger.json"
    if sp.is_file():
        try:
            ledger = _json(sp)
        except ReplayEvidenceError as exc:
            snapshot_notes.append(str(exc))
    else:
        snapshot_notes.append("snapshot_sha_ledger.json missing")
    missing_ledger = [k for k in fold_ids if f"fold{k}" not in ledger]
    if missing_ledger:
        snapshot_notes.append(f"cross-return snapshot ledger missing folds: {missing_ledger}")
    fold_entries = [ledger.get(f"fold{k}") for k in fold_ids
                    if isinstance(ledger.get(f"fold{k}"), Mapping)]
    modern = [v for v in fold_entries if v.get("content_tree_sha256")]
    legacy = [v for v in fold_entries if not v.get("content_tree_sha256")]
    if legacy:
        snapshot_notes.append(
            f"legacy snapshot entries lack content-tree algorithm: {len(legacy)}")
    algorithms = {str(v.get("content_tree_algorithm", "")) for v in modern}
    if "" in algorithms:
        snapshot_notes.append("content-tree digest present without algorithm id")
    if len(algorithms - {""}) > 1:
        snapshot_notes.append("cross-return content-tree algorithms differ")
    modern_hashes = {str(v.get("content_tree_sha256")) for v in modern}
    if len(modern_hashes) > 1:
        snapshot_notes.append("cross-return content-tree digests differ")
    if modern and legacy:
        snapshot_notes.append("mixed legacy raw SHA and content-tree semantics are not comparable")

    events: list[dict[str, Any]] = []
    ep = batch / "nested_score_once.jsonl"
    score_root_notes: list[str] = []
    if ep.is_file():
        try:
            events = _events(ep)
        except ReplayEvidenceError as exc:
            score_root_notes.append(str(exc))
    else:
        score_root_notes.append("nested_score_once.jsonl missing")

    protocol_folds = {
        int(row.get("nested_k")): row for row in protocol.get("nested_k_all", [])
        if isinstance(row, Mapping) and str(row.get("nested_k", "")).isdigit()
    }
    fold_rows: list[FoldEvidence] = []
    for k in fold_ids:
        fd = batch / f"fold{k}"
        collection_notes: list[str] = []
        for name in ("fold_summary.json", "outer_result.json", ".score_lock"):
            if not (fd / name).is_file():
                collection_notes.append(f"fold{k}/{name} missing")
        summary: dict[str, Any] = {}
        outer: dict[str, Any] = {}
        for p, target in ((fd / "fold_summary.json", "summary"),
                          (fd / "outer_result.json", "outer")):
            if p.is_file():
                try:
                    if target == "summary":
                        summary = _json(p)
                    else:
                        outer = _json(p)
                except ReplayEvidenceError as exc:
                    collection_notes.append(str(exc))

        fold_protocol_notes: list[str] = []
        if summary:
            if summary.get("nested_k") != k:
                fold_protocol_notes.append("fold_summary nested_k mismatch")
            if protocol_hash and summary.get("batch_hash") != protocol_hash:
                fold_protocol_notes.append("fold_summary batch_hash mismatch")
            # Historical field name says "manifest_sha256", while the producer
            # stored the canonical semantic protocol digest.  Accept that
            # authority and the older raw-file digest, but nothing else.
            accepted_manifest_hashes = {None, protocol_hash,
                                        _sha(pm) if pm.is_file() else None}
            if summary.get("protocol_manifest_sha256") not in accepted_manifest_hashes:
                fold_protocol_notes.append("fold_summary protocol manifest hash mismatch")
        if outer:
            if outer.get("nested_k") != k or outer.get("score_once") is not True:
                fold_protocol_notes.append("outer_result fold/score_once marker mismatch")
            pbound = protocol_folds.get(k)
            if pbound:
                for key in ("val_start", "val_end", "train_mine_end", "train_select_end"):
                    if (outer.get("boundary") or {}).get(key) != pbound.get(key):
                        fold_protocol_notes.append(f"outer boundary mismatch: {key}")
            if summary and summary.get("window") != outer.get("window"):
                fold_protocol_notes.append("summary/outer window mismatch")
            sm = summary.get("outer_once") or {}
            om = outer.get("metrics") or {}
            for key in ("final_score", "ic_mean", "annual_excess", "mean_turnover"):
                if key in om and (key not in sm or abs(float(sm[key]) - float(om[key])) > 1e-9):
                    fold_protocol_notes.append(f"summary/outer metric mismatch: {key}")

        fold_score_notes = list(score_root_notes)
        matching = [r for r in events if r.get("nested_k") == k and
                    (not protocol_hash or r.get("batch") == protocol_hash[:12])]
        auth = [r for r in matching if r.get("event") == "authorized"]
        scored = [r for r in matching if r.get("event") == "scored"]
        if len(auth) != 1 or len(scored) != 1:
            fold_score_notes.append(
                f"expected one authorized and one scored event; got {len(auth)}/{len(scored)}")
        result_sha = _sha(fd / "outer_result.json") if (fd / "outer_result.json").is_file() else None
        if scored and scored[0].get("result_hash") != result_sha:
            fold_score_notes.append("scored.result_hash does not bind current outer_result")
        if auth and outer:
            auth_hashes = set((auth[0].get("refit_prediction_sha256") or {}).values())
            result_hashes = set((outer.get("refit_prediction_sha256") or {}).values())
            if not result_hashes or auth_hashes != result_hashes:
                fold_score_notes.append("authorized refit hashes do not equal outer_result hashes")
            if auth[0].get("inner_protocol_hash") != (outer.get("recipe") or {}).get("inner_protocol_hash"):
                fold_score_notes.append("authorized inner protocol hash mismatch")

        fold_snapshot_notes = []
        fold_snapshot_entry = ledger.get(f"fold{k}")
        if fold_snapshot_entry is None:
            fold_snapshot_notes.append("return snapshot ledger entry missing")
        elif not isinstance(fold_snapshot_entry, Mapping):
            fold_snapshot_notes.append("return snapshot ledger entry is not an object")
        elif not fold_snapshot_entry.get("content_tree_sha256"):
            fold_snapshot_notes.append("legacy entry lacks content-tree digest")
        elif not fold_snapshot_entry.get("content_tree_algorithm"):
            fold_snapshot_notes.append("content-tree algorithm id missing")
        n = numeric.get(k, "UNKNOWN")
        numeric_notes = [] if n != "UNKNOWN" else ["no hash-bound numerical evidence"]
        fold_rows.append(FoldEvidence(
            k, _status(collection_notes), _provenance_status(provenance_notes, permanent),
            _status(fold_protocol_notes), _status(fold_score_notes),
            _snapshot_status(fold_snapshot_notes), Check(n, numeric_notes), result_sha,
        ))

    collection_all = [n for f in fold_rows for n in f.collection.notes]
    protocol_all = protocol_notes + [n for f in fold_rows for n in f.protocol.notes]
    score_all = score_root_notes + [n for f in fold_rows for n in f.score_once.notes]
    numeric_values = [f.numerical_replay.status for f in fold_rows]
    if "DIVERGED" in numeric_values:
        num_check = Check("DIVERGED", [f"fold{f.fold}" for f in fold_rows
                                        if f.numerical_replay.status == "DIVERGED"])
        verdict = "NUMERICAL_REPLAY_DIVERGED"
    elif all(x == "BITWISE_MATCH" for x in numeric_values):
        num_check = Check("BITWISE_MATCH", [])
        verdict = "REPLAY_EVIDENCE_COMPLETE"
    else:
        num_check = Check("UNKNOWN", [f"fold{f.fold}" for f in fold_rows
                                       if f.numerical_replay.status == "UNKNOWN"])
        verdict = "NUMERICAL_REPLAY_UNRESOLVED"
    hard_fail = bool(collection_all or provenance_notes or protocol_all or score_all
                     or snapshot_notes)
    if hard_fail:
        verdict = ("NUMERICAL_REPLAY_DIVERGED_EVIDENCE_INCOMPLETE"
                   if "DIVERGED" in numeric_values else "EVIDENCE_INCOMPLETE")

    return EvidenceMatrix(
        schema="replay-evidence-matrix-v2",
        batch_directory=str(batch.resolve()),
        protocol_sha256=protocol_hash,
        protocol_short_id=protocol_hash[:12] if protocol_hash else None,
        collection=_status(collection_all),
        provenance=_provenance_status(provenance_notes, permanent),
        protocol=_status(protocol_all),
        score_once=_status(score_all),
        snapshot=_snapshot_status(snapshot_notes),
        numerical_replay=num_check,
        evidence_integrity_gate=not hard_fail,
        policy_verdict=verdict,
        folds=fold_rows,
        permanent_gaps=permanent,
    )
