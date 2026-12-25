"""Portable immutable evidence archive. Each source has an independent Zstd frame."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import pyarrow as pa


def _files(folder):
    for base, dirs, files in os.walk(folder, onerror=_raise):
        for name in sorted(dirs + files):
            path = Path(base) / name
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise ValueError(f"linked evidence: {path}")
        for name in sorted(files):
            if name in {"field_provenance.json", "bars.json", "response.json", "normalized.json"} or (
                    name.startswith("response_") and name.endswith(".json")):
                yield Path(base) / name


def _raise(error):
    raise error


def _extract(index, stream, name, expected=None):
    row = index.execute("""SELECT sha, offset, size, original FROM entries JOIN blocks USING(sha)
                           WHERE name=?""", (name,)).fetchone()
    if row is None:
        raise KeyError(name)
    sha, offset, size, original = row
    if expected is not None and sha != expected:
        raise ValueError("original evidence digest mismatch")
    stream.seek(offset)
    compressed = stream.read(size)
    if len(compressed) != size:
        raise ValueError("truncated evidence block")
    raw = pa.decompress(compressed, decompressed_size=original, codec="zstd", asbytes=True)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("corrupt evidence block")
    return raw


def read_evidence(archive, name, expected_sha256=None):
    """Read one entry by source-relative path, optionally bound to an external receipt."""
    archive = Path(archive)
    db = (archive / "index.sqlite3").resolve().as_uri() + "?mode=ro"
    index = sqlite3.connect(db, uri=True)
    try:
        with (archive / "evidence.zst").open("rb") as stream:
            return _extract(index, stream, name, expected_sha256)
    finally:
        index.close()


def pack_evidence(folder, destination):
    """Build beside the destination, verify every byte before publishing. Never unlink inputs."""
    folder, destination = Path(folder).resolve(), Path(destination).resolve()
    if not folder.is_dir() or destination.exists() or destination.is_relative_to(folder):
        raise ValueError("select an existing batch and a new, separate archive directory")
    codec = pa.Codec("zstd", compression_level=3)
    count = total = 0
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "batch"
        stage.mkdir()
        index = sqlite3.connect(stage / "index.sqlite3")
        try:
            index.executescript("""
                CREATE TABLE blocks(sha TEXT PRIMARY KEY, offset INTEGER, size INTEGER, original INTEGER);
                CREATE TABLE entries(name TEXT PRIMARY KEY, sha TEXT NOT NULL REFERENCES blocks);
            """)
            with (stage / "evidence.zst").open("wb") as stream:
                for src in _files(folder):
                    raw = src.read_bytes()
                    sha = hashlib.sha256(raw).hexdigest()
                    if not index.execute("SELECT 1 FROM blocks WHERE sha=?", (sha,)).fetchone():
                        data = codec.compress(raw)
                        index.execute("INSERT INTO blocks VALUES (?,?,?,?)", (sha, stream.tell(), len(data), len(raw)))
                        stream.write(data)
                    index.execute("INSERT INTO entries VALUES (?,?)", (src.relative_to(folder).as_posix(), sha))
                    count += 1
                    total += len(raw)
                stream.flush()
                os.fsync(stream.fileno())
                packed = stream.tell()
            if not count:
                raise ValueError("no evidence found")
            index.commit()
            verified = 0
            with (stage / "evidence.zst").open("rb") as stream:
                for src in _files(folder):
                    name = src.relative_to(folder).as_posix()
                    if _extract(index, stream, name) != src.read_bytes():
                        raise ValueError(f"source changed: {name}")
                    verified += 1
            if verified != count:
                raise ValueError("evidence inventory changed")
        finally:
            index.close()
        summary = dict(files=count, original=total, packed=packed, verified=verified,
                       index_sha256=hashlib.sha256((stage / "index.sqlite3").read_bytes()).hexdigest())
        (stage / "manifest.json").write_text(json.dumps(summary), encoding="utf8")
        stage.rename(destination)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(pack_evidence(args.batch, args.destination)))
