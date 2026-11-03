"""Fail-closed replay package creation, verification, and atomic publication."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import unicodedata
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterable, Mapping

CHUNK = 1024 * 1024
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", "clock$",
                     *(f"com{i}" for i in range(1, 10)),
                     *(f"lpt{i}" for i in range(1, 10))}
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400


class ReplayPackageError(ValueError):
    """The return package is unsafe, incomplete, or inconsistent."""


@dataclass(frozen=True)
class PackageLimits:
    max_files: int = 20_000
    max_member_bytes: int = 8 * 1024**3
    max_total_bytes: int = 64 * 1024**3
    max_compression_ratio: float = 2_000.0
    max_path_length: int = 240


@dataclass(frozen=True)
class FileRecord:
    rel: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class PackageReport:
    schema: str
    zip_sha256: str
    zip_bytes: int
    content_tree_sha256: str
    file_count: int
    total_uncompressed_bytes: int
    files: tuple[FileRecord, ...]
    published_to: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["files"] = [asdict(x) for x in self.files]
        return d


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _safe_rel(raw: str, limits: PackageLimits) -> str:
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise ReplayPackageError("empty or NUL-containing member name")
    if "\\" in raw or ":" in raw:
        raise ReplayPackageError(f"backslash is forbidden in member path: {raw!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ReplayPackageError(f"control character in member path: {raw!r}")
    if len(raw) > limits.max_path_length:
        raise ReplayPackageError(f"member path is too long: {raw!r}")
    if raw.startswith(("/", "//")) or re.match(r"^[A-Za-z]:", raw):
        raise ReplayPackageError(f"absolute/drive/UNC member path: {raw!r}")
    p = PurePosixPath(raw)
    if any(part in {"", ".", ".."} for part in p.parts):
        raise ReplayPackageError(f"non-canonical member path: {raw!r}")
    for part in p.parts:
        if part.endswith((" ", ".")):
            raise ReplayPackageError(f"Windows-ambiguous member path: {raw!r}")
        if part.split(".", 1)[0].casefold() in _WINDOWS_RESERVED:
            raise ReplayPackageError(f"Windows reserved member path: {raw!r}")
    canonical = p.as_posix()
    if canonical != raw.rstrip("/"):
        raise ReplayPackageError(f"non-canonical member path: {raw!r}")
    return canonical


def _collision_key(rel: str) -> str:
    return unicodedata.normalize("NFC", rel).casefold()


def _reject_prefix_collisions(paths: Iterable[str]) -> None:
    keys = {_collision_key(x): x for x in paths}
    for key, rel in keys.items():
        parts = PurePosixPath(key).parts
        for n in range(1, len(parts)):
            parent = "/".join(parts[:n])
            if parent in keys:
                raise ReplayPackageError(
                    f"file/directory prefix collision: {keys[parent]!r} and {rel!r}")


def _is_reparse(stat_result: os.stat_result) -> bool:
    return bool(getattr(stat_result, "st_file_attributes", 0)
                & _FILE_ATTRIBUTE_REPARSE_POINT)


def _safe_source_path(source_root: Path, rel: str) -> Path:
    root = Path(source_root).resolve(strict=True)
    p = root.joinpath(*PurePosixPath(rel).parts)
    try:
        resolved = p.resolve(strict=True)
    except OSError as exc:
        raise ReplayPackageError(f"cannot resolve source file {rel}: {exc}") from exc
    if not resolved.is_relative_to(root):
        raise ReplayPackageError(f"source escapes collection root: {rel}")
    current = root
    for part in PurePosixPath(rel).parts:
        current = current / part
        st = current.lstat()
        if stat.S_ISLNK(st.st_mode) or _is_reparse(st):
            raise ReplayPackageError(f"symlink/reparse source is forbidden: {rel}")
    st = p.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ReplayPackageError(f"source is not a regular file: {rel}")
    return p


def _is_special(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    if not mode:
        return False
    kind = stat.S_IFMT(mode)
    return kind not in {0, stat.S_IFREG, stat.S_IFDIR}


def _manifest_records(manifest: Mapping[str, Any], limits: PackageLimits) -> dict[str, FileRecord]:
    items = manifest.get("files")
    if not isinstance(items, list) or not items:
        raise ReplayPackageError("manifest.files must be a non-empty list")
    if len(items) > limits.max_files:
        raise ReplayPackageError("manifest exceeds max_files")
    out: dict[str, FileRecord] = {}
    folded: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping):
            raise ReplayPackageError("manifest file entry must be an object")
        rel = _safe_rel(str(item.get("rel", item.get("path", ""))), limits)
        low = _collision_key(rel)
        if rel in out or low in folded:
            raise ReplayPackageError(f"duplicate or case-colliding manifest path: {rel}")
        digest = str(item.get("sha256", "")).lower()
        if not _SHA256.fullmatch(digest):
            raise ReplayPackageError(f"invalid sha256 for {rel}")
        try:
            size = int(item["bytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ReplayPackageError(f"missing/invalid bytes for {rel}") from exc
        if size < 0 or size > limits.max_member_bytes:
            raise ReplayPackageError(f"invalid declared size for {rel}: {size}")
        out[rel] = FileRecord(rel, size, digest)
        folded.add(low)
    _reject_prefix_collisions(out)
    return out


def content_tree_sha256(records: Iterable[FileRecord]) -> str:
    rows = [asdict(x) for x in sorted(records, key=lambda x: x.rel)]
    raw = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def inspect_zip_content_tree(
    zip_path: Path, *, limits: PackageLimits = PackageLimits()
) -> tuple[tuple[FileRecord, ...], str]:
    """Hash every regular member of an unmanifested nested ZIP safely.

    This is used for source snapshots, where the enclosing replay manifest
    authenticates the raw snapshot ZIP and this function supplies a stable
    content identity across harmless ZIP metadata changes.
    """
    try:
        zf = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ReplayPackageError(f"invalid nested ZIP: {exc}") from exc
    measured: list[FileRecord] = []
    try:
        infos = zf.infolist()
        if not infos or len(infos) > limits.max_files:
            raise ReplayPackageError("nested ZIP has invalid file count")
        names: dict[str, zipfile.ZipInfo] = {}
        folded: set[str] = set()
        total = 0
        for info in infos:
            rel = _safe_rel(info.filename, limits)
            if info.is_dir():
                raise ReplayPackageError(f"directory entries are forbidden: {rel}")
            if info.flag_bits & 0x1:
                raise ReplayPackageError(f"encrypted member is forbidden: {rel}")
            if _is_special(info):
                raise ReplayPackageError(f"symlink/special member is forbidden: {rel}")
            key = _collision_key(rel)
            if rel in names or key in folded:
                raise ReplayPackageError(f"duplicate or case-colliding ZIP path: {rel}")
            if info.file_size > limits.max_member_bytes:
                raise ReplayPackageError(f"nested member exceeds size limit: {rel}")
            if info.file_size / max(info.compress_size, 1) > limits.max_compression_ratio:
                raise ReplayPackageError(f"nested compression ratio exceeds limit: {rel}")
            total += info.file_size
            if total > limits.max_total_bytes:
                raise ReplayPackageError("nested ZIP exceeds total size limit")
            names[rel] = info
            folded.add(key)
        _reject_prefix_collisions(names)
        for rel in sorted(names):
            h, count = hashlib.sha256(), 0
            try:
                with zf.open(names[rel], "r") as src:
                    for block in iter(lambda: src.read(CHUNK), b""):
                        count += len(block)
                        if count > names[rel].file_size:
                            raise ReplayPackageError(f"nested member grew while reading: {rel}")
                        h.update(block)
            except (OSError, EOFError, zipfile.BadZipFile) as exc:
                raise ReplayPackageError(f"nested ZIP CRC/read failure for {rel}: {exc}") from exc
            if count != names[rel].file_size:
                raise ReplayPackageError(f"nested member size mismatch: {rel}")
            measured.append(FileRecord(rel, count, h.hexdigest()))
    finally:
        zf.close()
    rows = tuple(measured)
    return rows, content_tree_sha256(rows)


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayPackageError(f"cannot parse manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReplayPackageError("manifest root must be an object")
    return value


def verify_package(
    zip_path: Path, manifest: Path | Mapping[str, Any], *,
    expected_zip_sha256: str | None = None,
    extract_to: Path | None = None,
    limits: PackageLimits = PackageLimits(),
) -> PackageReport:
    """Verify every byte and optionally extract into an empty staging directory.

    The ZIP member set must equal the manifest member set.  Direct extraction
    to a canonical batch directory is intentionally unsupported.
    """
    zip_path = Path(zip_path)
    man = load_manifest(Path(manifest)) if isinstance(manifest, (str, Path)) else dict(manifest)
    expected = (expected_zip_sha256 or "").lower()
    if not _SHA256.fullmatch(expected):
        raise ReplayPackageError("an out-of-band authoritative 64-hex zip_sha256 is required")
    declared_zip = str(man.get("zip_sha256", "")).lower()
    if declared_zip and declared_zip != expected:
        raise ReplayPackageError("manifest zip_sha256 disagrees with out-of-band authority")
    actual_zip = sha256_file(zip_path)
    if actual_zip != expected:
        raise ReplayPackageError(f"ZIP sha256 mismatch: {actual_zip} != {expected}")
    declared = _manifest_records(man, limits)
    if extract_to is not None:
        extract_to = Path(extract_to)
        if extract_to.exists() and any(extract_to.iterdir()):
            raise ReplayPackageError(f"staging directory is not empty: {extract_to}")
        extract_to.mkdir(parents=True, exist_ok=True)

    try:
        zf = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ReplayPackageError(f"invalid ZIP: {exc}") from exc
    measured: list[FileRecord] = []
    try:
        infos = zf.infolist()
        if len(infos) > limits.max_files:
            raise ReplayPackageError("ZIP exceeds max_files")
        names: dict[str, zipfile.ZipInfo] = {}
        folded: set[str] = set()
        total = 0
        for info in infos:
            rel = _safe_rel(info.filename, limits)
            if info.is_dir():
                raise ReplayPackageError(f"directory entries are forbidden: {rel}")
            if info.flag_bits & 0x1:
                raise ReplayPackageError(f"encrypted member is forbidden: {rel}")
            if _is_special(info):
                raise ReplayPackageError(f"symlink/special member is forbidden: {rel}")
            key = _collision_key(rel)
            if rel in names or key in folded:
                raise ReplayPackageError(f"duplicate or case-colliding ZIP path: {rel}")
            if info.file_size > limits.max_member_bytes:
                raise ReplayPackageError(f"member exceeds max_member_bytes: {rel}")
            ratio = info.file_size / max(info.compress_size, 1)
            if ratio > limits.max_compression_ratio:
                raise ReplayPackageError(f"compression ratio exceeds limit: {rel}")
            total += info.file_size
            if total > limits.max_total_bytes:
                raise ReplayPackageError("ZIP exceeds max_total_bytes")
            names[rel] = info
            folded.add(key)
        _reject_prefix_collisions(names)
        if set(names) != set(declared):
            extra = sorted(set(names) - set(declared))
            missing = sorted(set(declared) - set(names))
            raise ReplayPackageError(f"manifest/member set mismatch; extra={extra}, missing={missing}")

        for rel in sorted(names):
            info, want = names[rel], declared[rel]
            if info.file_size != want.bytes:
                raise ReplayPackageError(f"ZIP header size mismatch for {rel}")
            h, count = hashlib.sha256(), 0
            dst = extract_to.joinpath(*PurePosixPath(rel).parts) if extract_to else None
            if dst:
                dst.parent.mkdir(parents=True, exist_ok=True)
            out: BinaryIO | None = dst.open("xb") if dst else None
            try:
                with zf.open(info, "r") as src:
                    while True:
                        block = src.read(CHUNK)
                        if not block:
                            break
                        count += len(block)
                        if count > want.bytes or count > limits.max_member_bytes:
                            raise ReplayPackageError(f"streamed size exceeds declaration for {rel}")
                        h.update(block)
                        if out:
                            out.write(block)
            except (OSError, EOFError, zipfile.BadZipFile) as exc:
                raise ReplayPackageError(f"CRC/read failure for {rel}: {exc}") from exc
            finally:
                if out:
                    out.close()
            got = h.hexdigest()
            if count != want.bytes or got != want.sha256:
                raise ReplayPackageError(f"content mismatch for {rel}")
            measured.append(FileRecord(rel, count, got))
    finally:
        zf.close()
    tree = content_tree_sha256(measured)
    declared_tree = man.get("content_tree_sha256")
    if declared_tree and tree != declared_tree:
        raise ReplayPackageError("content_tree_sha256 mismatch")
    return PackageReport(
        schema="replay-package-verification-v2",
        zip_sha256=actual_zip,
        zip_bytes=zip_path.stat().st_size,
        content_tree_sha256=tree,
        file_count=len(measured),
        total_uncompressed_bytes=sum(x.bytes for x in measured),
        files=tuple(measured),
    )


def verify_and_publish(
    zip_path: Path, manifest: Path | Mapping[str, Any], destination: Path, *,
    expected_zip_sha256: str | None = None,
    limits: PackageLimits = PackageLimits(),
) -> PackageReport:
    """Verify in a sibling staging directory, then atomically rename it."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ReplayPackageError(f"publish destination already exists: {destination}")
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    try:
        report = verify_package(
            zip_path, manifest, expected_zip_sha256=expected_zip_sha256,
            extract_to=stage, limits=limits,
        )
        os.replace(stage, destination)
        return PackageReport(**{**asdict(report), "files": report.files,
                                "published_to": str(destination.resolve())})
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def build_manifest(source_root: Path, relative_files: Iterable[str], **metadata: Any) -> dict[str, Any]:
    records: list[FileRecord] = []
    seen: set[str] = set()
    limits = PackageLimits()
    for raw in sorted(relative_files):
        rel = _safe_rel(raw, limits)
        key = _collision_key(rel)
        if key in seen:
            raise ReplayPackageError(f"duplicate/case collision in source list: {rel}")
        p = _safe_source_path(source_root, rel)
        records.append(FileRecord(rel, p.stat().st_size, sha256_file(p)))
        seen.add(key)
    _reject_prefix_collisions(x.rel for x in records)
    if not records:
        raise ReplayPackageError("refusing to build an empty package")
    return {
        "schema": "replay-package-manifest-v2",
        **metadata,
        "files": [asdict(x) for x in records],
        "content_tree_sha256": content_tree_sha256(records),
    }


def write_deterministic_zip(source_root: Path, manifest: Mapping[str, Any], output: Path) -> str:
    """Write only manifest-listed regular files, with fixed ZIP metadata."""
    records = _manifest_records(manifest, PackageLimits())
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ReplayPackageError(f"output already exists: {output}")
    tmp = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    try:
        with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                             allowZip64=True) as zf:
            for rel in sorted(records):
                p = _safe_source_path(source_root, rel)
                rec = records[rel]
                zi = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.create_system = 3
                zi.external_attr = (stat.S_IFREG | 0o644) << 16
                h, count = hashlib.sha256(), 0
                with p.open("rb") as src, zf.open(zi, "w", force_zip64=True) as dst:
                    for block in iter(lambda: src.read(CHUNK), b""):
                        count += len(block)
                        h.update(block)
                        dst.write(block)
                if count != rec.bytes or h.hexdigest() != rec.sha256:
                    raise ReplayPackageError(f"source changed after manifest creation: {rel}")
        os.replace(tmp, output)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return sha256_file(output)
