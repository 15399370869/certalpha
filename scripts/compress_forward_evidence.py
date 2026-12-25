"""Transparent Windows compression for closed forward evidence. No path rewriting."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from ctypes import wintypes as wt
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

ROOT = Path(__file__).resolve().parents[1] / "certalpha_runs"
BASE = ROOT / "factor_forward_accounts_20261103_v1"
NAMES = {"bars.json", "field_provenance.json", "response.json", "normalized.json"}
REPARSE, COMPRESSED = 0x400, 0x800


def candidates(root, campaign=None, restore=False):
    cutoff = time.time() - 3600
    todo = [p for p in root.glob("campaign*") if not campaign or p.name == campaign]
    while todo:
        folder = todo.pop()
        if not folder.is_dir() or folder.lstat().st_file_attributes & REPARSE:
            continue
        with os.scandir(folder) as entries:
            for item in entries:
                st = item.stat(follow_symlinks=False)
                if st.st_file_attributes & REPARSE:
                    continue
                if item.is_dir(follow_symlinks=False):
                    if folder.parent != root or item.name.endswith("_sources") or item.name in ("mcp_assembled", "mcp_required"):
                        todo.append(Path(item.path))
                elif (item.name in NAMES or item.name.startswith("response_") and item.name.endswith(".json")):
                    if (st.st_size > 4096 and st.st_mtime < cutoff and
                            bool(st.st_file_attributes & COMPRESSED) == restore):
                        yield Path(item.path)


class Ntfs:
    def __init__(self):
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        self.open = kernel.CreateFileW
        self.open.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE)
        self.open.restype = wt.HANDLE
        self.io = kernel.DeviceIoControl
        self.io.argtypes = (wt.HANDLE, wt.DWORD, wt.LPVOID, wt.DWORD, wt.LPVOID, wt.DWORD,
                            ct.POINTER(wt.DWORD), wt.LPVOID)
        self.size = kernel.GetCompressedFileSizeW
        self.size.argtypes = (wt.LPCWSTR, ct.POINTER(wt.DWORD))
        self.size.restype = wt.DWORD
        self.close = kernel.CloseHandle
        self.close.argtypes = (wt.HANDLE,)

    def allocated(self, path):
        high = wt.DWORD()
        ct.set_last_error(0)
        low = self.size(str(path), ct.byref(high))
        if low == 0xffffffff and ct.get_last_error():
            raise ct.WinError(ct.get_last_error())
        return (high.value << 32) + low

    def change(self, path, restore, expected=None):
        import msvcrt
        # OPEN_EXISTING, permit readers but no concurrent writer or replacement.
        handle = self.open(str(path), 0xc0000000, 1, None, 3, 0x00200000, None)
        if handle == wt.HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except Exception:
            self.close(handle)
            raise
        with os.fdopen(fd, "rb") as stream:
            st = path.lstat()
            if st.st_file_attributes & REPARSE or st.st_nlink != 1:
                raise ValueError("linked evidence")
            before = self.allocated(path)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected is not None and expected != digest:
                raise ValueError("evidence changed since compression")
            mode = wt.WORD(0 if restore else 1)
            returned = wt.DWORD()
            if not self.io(handle, 0x9c040, ct.byref(mode), 2, None, 0, ct.byref(returned), None):
                raise ct.WinError(ct.get_last_error())
            stream.seek(0)
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise RuntimeError(f"evidence verification failed: {path}")
            return digest, before, self.allocated(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--restore-from", type=Path, help="decompress only unchanged paths from this receipt")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not BASE.is_dir() or BASE.is_symlink() or BASE.is_junction():
        raise ValueError("expected a local campaign root")
    import itertools
    expected = {}
    if args.restore_from:
        receipt = args.restore_from.resolve()
        if receipt.parent != (ROOT / "storage_receipts").resolve() or not receipt.name.endswith("-compress.sqlite3"):
            raise ValueError("expected a local compression receipt")
        source = sqlite3.connect(receipt.as_uri() + "?mode=ro", uri=True)
        try:
            expected = dict(source.execute("SELECT path,sha256 FROM audit WHERE error IS NULL AND sha256 IS NOT NULL"))
        finally:
            source.close()
    restore = args.restore_from is not None
    targets = candidates(BASE, args.campaign, restore)
    if restore:
        targets = (p for p in targets if str(p.relative_to(BASE)) in expected)
    paths = itertools.islice(targets, args.limit)
    if not args.apply:
        print("eligible", sum(1 for _ in paths))
        return
    nt = Ntfs()
    def process(path):
        rel = str(path.relative_to(BASE))
        try:
            return (rel, *nt.change(path, restore, expected.get(rel)), None)
        except (OSError, ValueError) as exc:
            return (rel, None, 0, 0, str(exc))
    journal = ROOT / "storage_receipts"
    journal.mkdir(exist_ok=True)
    db = journal / f"{time.time_ns()}-{'restore' if restore else 'compress'}.sqlite3"
    print(db, flush=True)
    with sqlite3.connect(db) as con, ThreadPoolExecutor(max_workers=args.workers) as pool:
        con.execute("CREATE TABLE audit(path TEXT PRIMARY KEY, sha256 TEXT, before_bytes INTEGER, after_bytes INTEGER, error TEXT)")
        count = failed = saved = 0
        while batch := list(itertools.islice(paths, 512)):
            results = list(pool.map(process, batch))
            con.executemany("INSERT INTO audit VALUES (?,?,?,?,?)", results)
            con.commit()
            count += len(results)
            failed += sum(bool(r[-1]) for r in results)
            saved += sum(r[2]-r[3] for r in results)
            if count % 10240 == 0 or count == len(results):
                print(count, failed, saved, flush=True)
            if failed >= 20:
                break
    print(json.dumps(dict(visited=count, failed=failed, size_delta=saved)), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
