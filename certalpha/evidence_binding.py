"""Byte verification of historical evidence inputs, independent of live code.

No training, parquet decoding or holdout evaluation takes place here. Every
registered input is hashed on every verification; hashes are not authenticity
signatures and do not replace controlled registration/review.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ValueError("evidence path must be a portable project-relative path")
    path = Path(relative)
    if path.is_absolute() or any(p in (".", "..") for p in relative.split("/")):
        raise ValueError("evidence path traversal is forbidden")
    target = root.joinpath(path).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError("evidence path escapes bound root")
    return target


def _read_bound(root: Path, path: str, expected: str) -> dict:
    target = local_path(root, path)
    raw = target.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"evidence file hash mismatch: {path}")
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        raise ValueError(f"evidence JSON must be an object: {path}")
    return doc


def _files(root: Path, rows: list) -> dict[str, str]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("evidence manifest files must be nonempty")
    hashes = {}
    for row in rows:
        rel = row["rel"]
        if rel in hashes:
            raise ValueError(f"duplicate evidence file: {rel}")
        path = local_path(root, rel)
        before = path.stat()
        actual = sha_file(path)
        after = path.stat()
        if ((before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                or after.st_size != row["bytes"] or actual != row["sha256"]):
            raise ValueError(f"evidence input bytes changed: {rel}")
        hashes[rel] = actual
    return hashes


def _pointer(doc, pointer: str):
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("artifact relation needs a JSON pointer")
    value = doc
    for part in pointer[1:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def verify_binding(entry: dict, root: Path) -> dict:
    binding = entry.get("integrity_binding")
    if not isinstance(binding, dict) or binding.get("schema") != "certalpha.evidence-input-binding/v1":
        raise ValueError("ACTIVE evidence requires an integrity_binding")
    # code_sha256 now denotes the byte hash of the preserved code manifest,
    # not one verifier script. Original script hashes remain in certificate links.
    code = _read_bound(root, binding["code_manifest_path"], entry["code_sha256"])
    if code.get("schema") != "certalpha.evidence-code-snapshot/v1":
        raise ValueError("unsupported evidence code manifest")
    code_root = local_path(root, binding["code_root_path"])
    code_files = _files(code_root, code["files"])
    data = _read_bound(root, binding["data_manifest_path"], binding["data_manifest_sha256"])
    calculated_data = hashlib.sha256(canonical({k: v for k, v in data.items()
                                              if k != "manifest_sha256"})).hexdigest()
    if data.get("manifest_sha256") != calculated_data or entry["data_sha256"] != calculated_data:
        raise ValueError("evidence data root hash mismatch")
    data_files = _files(local_path(root, binding["data_root_path"]), data["files"])
    protocol = _read_bound(root, binding["protocol_snapshot_path"], binding["protocol_sha256"])
    links = _read_bound(root, binding["links_manifest_path"], binding["links_manifest_sha256"])
    expected = {
        "evidence_id": entry["evidence_id"], "artifact_path": entry["artifact_path"],
        "artifact_sha256": entry["artifact_sha256"], "code_sha256": entry["code_sha256"],
        "data_sha256": entry["data_sha256"], "protocol_ref": entry["protocol_ref"],
        "protocol_sha256": binding["protocol_sha256"],
    }
    if links.get("schema") != "certalpha.evidence-artifact-links/v1" or any(
            links.get(k) != v for k, v in expected.items()):
        raise ValueError("artifact/code/data/protocol binding mismatch")
    artifact = _read_bound(root, entry["artifact_path"], entry["artifact_sha256"])
    docs = {entry["artifact_path"]: artifact}
    support_hashes = {}
    for support in links.get("support_files", []):
        path = support["path"]
        if path in docs:
            raise ValueError("duplicate support file")
        docs[path] = _read_bound(root, path, support["sha256"])
        support_hashes[path] = support["sha256"]
    # A reachable hash chain from the retained artifact must cover code, data
    # and protocol. A separate, self-asserted manifest alone is not evidence.
    reached = {entry["artifact_path"]}
    covered_code, covered_kinds = set(), set()
    pending = list(links["relations"])
    while pending:
        remaining = []
        for relation in pending:
            source = relation["source"]
            if source not in reached:
                remaining.append(relation)
                continue
            target = relation["target"]
            kind = target["kind"]
            if kind == "code":
                expected_hash = code_files[target["rel"]]
                covered_code.add(target["rel"])
            elif kind == "data":
                expected_hash = calculated_data
            elif kind == "protocol":
                expected_hash = binding["protocol_sha256"]
            elif kind == "support":
                path = target["path"]
                expected_hash = support_hashes[path]
                if target.get("self_hash_field"):
                    field = target["self_hash_field"]
                    expected_hash = hashlib.sha256(canonical(
                        {k: v for k, v in docs[path].items() if k != field})).hexdigest()
                    if docs[path].get(field) != expected_hash:
                        raise ValueError("support manifest self-hash mismatch")
                reached.add(path)
            else:
                raise ValueError("unknown evidence relation type")
            if _pointer(docs[source], relation["pointer"]) != expected_hash:
                raise ValueError(f"artifact relation mismatch: {source}{relation['pointer']}")
            covered_kinds.add(kind)
        if len(remaining) == len(pending):
            raise ValueError("unreachable artifact input relation")
        pending = remaining
    if covered_code != set(code_files) or not {"code", "data", "protocol"} <= covered_kinds:
        raise ValueError("artifact input relations do not cover code/data/protocol")
    if set(docs) != reached:
        raise ValueError("unlinked support evidence")
    return {"status": "VERIFIED", "code_files": len(code_files), "data_files": len(data_files),
            "protocol_sha256": binding["protocol_sha256"],
            "scope": code.get("scope", "registered frozen files only")}
