"""Real-byte integrity for explicitly scoped, portable evidence bundles.

Not a signature service, historical provenance guarantee, or metric calculator.
Keep the frozen expected manifest independently trusted, e.g. publish its hash.
Replacing BOTH a bundle and its expectations defeats any unsigned checksum.
Verification never refreshes expectations or reads cached project fingerprints.
Use a quiescent bundle; adversarial concurrent filesystem mutation is unsupported.
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "certalpha-evidence-integrity-v1"
SECTIONS = frozenset({"code", "config", "data", "artifact"})
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_DEVICES = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?\Z", re.I)


class IntegrityManifestError(ValueError):
    """Bundle or frozen expectation is invalid or unsafe."""


def _relative(value: Any, *, pattern: bool = False) -> str:
    if not isinstance(value, str) or not value or len(value) > 4096:
        raise IntegrityManifestError("relative path must be a nonempty string")
    if any(ord(c) < 32 for c in value) or "\\" in value or ":" in value:
        raise IntegrityManifestError("path contains nonportable or control characters")
    parts = value.split("/")
    if any(p in {"", ".", ".."} or p.endswith((" ", ".")) for p in parts):
        raise IntegrityManifestError("absolute, empty, or traversing path component")
    if any(_DEVICES.fullmatch(p) for p in parts):
        raise IntegrityManifestError("Windows device paths are forbidden")
    if not pattern and any(c in value for c in '*?[]<>|"'):
        raise IntegrityManifestError("file path contains reserved or wildcard characters")
    if pattern and (any(c in value for c in '<>|"') or any("**" in p and p != "**" for p in parts)):
        raise IntegrityManifestError("invalid glob pattern")
    return value


def _matches(path: str, pattern: str) -> bool:
    """Case-sensitive POSIX glob: ** matches zero or more path components."""
    pieces, globs = path.split("/"), pattern.split("/")

    def match(i: int, j: int) -> bool:
        if j == len(globs):
            return i == len(pieces)
        if globs[j] == "**":
            return match(i, j + 1) or (i < len(pieces) and match(i + 1, j))
        return i < len(pieces) and fnmatch.fnmatchcase(pieces[i], globs[j]) and match(i + 1, j + 1)

    return match(0, 0)


def _is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _root(root: str | os.PathLike[str]) -> Path:
    base = Path(os.path.abspath(root))
    # Resolving first would hide a link/junction in a parent component.
    for part in (base, *base.parents):
        if _is_link(part.lstat()):
            raise IntegrityManifestError("bundle root or ancestor is a link/reparse point")
    if not base.is_dir():
        raise IntegrityManifestError("bundle root is not a directory")
    return base


def _safe_path(base: Path, relative: str) -> Path:
    _relative(relative)
    current = base
    for component in relative.split("/"):
        current = current / component
        if _is_link(current.lstat()):
            raise IntegrityManifestError(f"link/reparse point forbidden: {relative}")
    if not current.resolve().is_relative_to(base.resolve()):
        raise IntegrityManifestError("resolved file escapes bundle root")
    return current


def _validate_scopes(scopes: Any) -> dict[str, list[str]]:
    if not isinstance(scopes, dict) or not scopes or not set(scopes).issubset(SECTIONS):
        raise IntegrityManifestError("sections must be a nonempty subset of code/config/data/artifact")
    normalized: dict[str, list[str]] = {}
    for section, patterns in scopes.items():
        if not isinstance(patterns, list) or not patterns:
            raise IntegrityManifestError(f"scopes must be a nonempty list: {section}")
        checked = [_relative(p, pattern=True) for p in patterns]
        if len(set(checked)) != len(checked):
            raise IntegrityManifestError(f"duplicate scope: {section}")
        normalized[section] = checked
    return normalized


def _discover(base: Path, scopes: Mapping[str, list[str]]) -> dict[str, list[str]]:
    output: dict[str, list[str]] = {}
    owners: dict[str, str] = {}
    folded: dict[str, str] = {}
    for section, patterns in scopes.items():
        paths: set[str] = set()
        for pattern in patterns:
            prefix: list[str] = []
            for component in pattern.split("/"):
                if any(c in component for c in "*?["):
                    break
                prefix.append(component)
            if prefix:
                candidate = base.joinpath(*prefix)
                if candidate.exists() or candidate.is_symlink():
                    _safe_path(base, "/".join(prefix))
            for candidate in base.glob(pattern):
                relative = candidate.relative_to(base).as_posix()
                safe = _safe_path(base, relative)
                if safe.is_file() and _matches(relative, pattern):
                    paths.add(relative)
                elif not safe.is_dir():
                    raise IntegrityManifestError(f"not a regular file: {relative}")
        for relative in sorted(paths):
            if relative in owners:
                raise IntegrityManifestError(f"file belongs to multiple sections: {relative}")
            if relative.casefold() in folded and folded[relative.casefold()] != relative:
                raise IntegrityManifestError("case-insensitive path collision")
            owners[relative] = section
            folded[relative.casefold()] = relative
        output[section] = sorted(paths)
    return output


def _digest(base: Path, relative: str) -> dict[str, Any]:
    path = _safe_path(base, relative)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise IntegrityManifestError(f"not a regular file: {relative}")
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino):
            raise IntegrityManifestError(f"file replaced during verification: {relative}")
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            count += len(chunk)
        after = os.fstat(stream.fileno())
    current = _safe_path(base, relative).stat()
    identities = {(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) for s in (before, opened, after, current)}
    if len(identities) != 1 or count != before.st_size:
        raise IntegrityManifestError(f"file changed while hashing: {relative}")
    return {"path": relative, "size_bytes": count, "sha256": digest.hexdigest()}


def build_manifest(root: str | os.PathLike[str], scopes: dict[str, list[str]]) -> dict[str, Any]:
    """Freeze bytes in explicit relative files/globs without writing any file.

    Example: {"code": ["code/**/*.py"], "config": ["config/*.json"],
              "data": ["data/*.parquet"], "artifact": ["results/*.json"]}.
    Each pattern must match a file. Additions are detected ONLY within scopes;
    explicit filenames do not whitelist an entire directory. Keep the manifest
    outside all scopes to avoid a self-hashing dependency.
    """
    base = _root(root)
    checked = _validate_scopes(scopes)
    discovered = _discover(base, checked)
    sections = {}
    for section, patterns in checked.items():
        for pattern in patterns:
            if not any(_matches(p, pattern) for p in discovered[section]):
                raise IntegrityManifestError(f"scope matches no regular files: {section}/{pattern}")
        sections[section] = {"scopes": patterns, "files": [_digest(base, p) for p in discovered[section]]}
    return {"schema": SCHEMA, "algorithm": "sha256", "sections": sections,
            "n_files": sum(len(v["files"]) for v in sections.values())}


def _validate_manifest(manifest: Any) -> dict[str, list[str]]:
    if not isinstance(manifest, dict) or set(manifest) != {"schema", "algorithm", "sections", "n_files"}:
        raise IntegrityManifestError("unexpected or missing top-level manifest fields")
    if manifest["schema"] != SCHEMA or manifest["algorithm"] != "sha256":
        raise IntegrityManifestError("unsupported manifest schema or digest algorithm")
    sections = manifest["sections"]
    if not isinstance(sections, dict):
        raise IntegrityManifestError("sections must be an object")
    for value in sections.values():
        if not isinstance(value, dict) or set(value) != {"scopes", "files"}:
            raise IntegrityManifestError("invalid section fields")
    scopes = _validate_scopes({s: v["scopes"] for s, v in sections.items()})
    seen: set[str] = set()
    count = 0
    for section, value in sections.items():
        if not isinstance(value["files"], list) or not value["files"]:
            raise IntegrityManifestError("section file list must be nonempty")
        for item in value["files"]:
            if not isinstance(item, dict) or set(item) != {"path", "size_bytes", "sha256"}:
                raise IntegrityManifestError("invalid file entry fields")
            relative = _relative(item["path"])
            if relative.casefold() in seen:
                raise IntegrityManifestError("duplicate or case-colliding manifest path")
            seen.add(relative.casefold())
            if not any(_matches(relative, p) for p in scopes[section]):
                raise IntegrityManifestError("manifest file is outside its declared scope")
            if type(item["size_bytes"]) is not int or item["size_bytes"] < 0:
                raise IntegrityManifestError("size_bytes must be a nonnegative integer")
            if not isinstance(item["sha256"], str) or not _HASH.fullmatch(item["sha256"]):
                raise IntegrityManifestError("sha256 must be exactly 64 lowercase hexadecimal characters")
            count += 1
        if any(not any(_matches(f["path"], p) for f in value["files"]) for p in scopes[section]):
            raise IntegrityManifestError("declared scope has no expected file")
    if type(manifest["n_files"]) is not int or manifest["n_files"] != count:
        raise IntegrityManifestError("n_files is inconsistent with frozen entries")
    return scopes


def verify_manifest(root: str | os.PathLike[str], manifest: Any) -> dict[str, Any]:
    """Compare actual bytes to caller-supplied frozen expectations, fail closed.

    The returned JSON-safe result reports missing/modified/unexpected files.
    This function never writes files or refreshes expected hashes.
    """
    result: dict[str, Any] = {"passed": False, "errors": [], "checked_files": 0, "expected_files": 0}
    try:
        scopes = _validate_manifest(manifest)
        result["expected_files"] = manifest["n_files"]
        base = _root(root)
        discovered = _discover(base, scopes)
        for section, value in manifest["sections"].items():
            expected = {item["path"]: item for item in value["files"]}
            actual_paths = set(discovered[section])
            for relative in sorted(set(expected) - actual_paths):
                result["errors"].append({"kind": "missing", "section": section, "path": relative})
            for relative in sorted(actual_paths - set(expected)):
                result["errors"].append({"kind": "unexpected", "section": section, "path": relative})
            for relative in sorted(set(expected) & actual_paths):
                actual = _digest(base, relative)
                result["checked_files"] += 1
                if actual != expected[relative]:
                    result["errors"].append({"kind": "modified", "section": section, "path": relative,
                                             "expected": expected[relative], "actual": actual})
        result["passed"] = not result["errors"] and result["checked_files"] == result["expected_files"]
    except (IntegrityManifestError, OSError, RuntimeError, TypeError, ValueError) as exc:
        # OSError messages can expose local absolute paths; do not serialize them.
        message = str(exc) if isinstance(exc, IntegrityManifestError) else type(exc).__name__
        result["errors"].append({"kind": "invalid_or_unreadable", "message": message})
    return result
