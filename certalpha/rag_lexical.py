"""Local, derived lexical data. Only source chunks may supply evidence text."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import hashlib
import logging
from pathlib import Path
import re
import sqlite3

import numpy as np
from scipy.sparse import csr_matrix

from ._paths import RUNS_DIR

_LOG = logging.getLogger(__name__)
_CACHE = Path(RUNS_DIR) / "rag_index_v1"
# Each Unicode code point fits in 21 bits. Adding one distinguishes NUL from padding.
_UNIT = 1 << 21
_RECORD = np.dtype([("gram", "<u8"), ("count", "<u2")])


def term_counts(text):
    text = re.sub(r"\s+", "", text[:2000].lower())
    chars = np.frombuffer(text.encode("utf-32le"), dtype="<u4").astype(np.uint64) + 1
    pairs = chars[:-1] * _UNIT + chars[1:]
    triples = pairs[:-1] * _UNIT + chars[2:]
    keys, counts = np.unique(np.concatenate((chars, pairs, triples)), return_counts=True)
    data = np.empty(len(keys), dtype=_RECORD)
    data["gram"], data["count"] = keys, counts
    return data


def _decode(code):
    chars = []
    while code:
        code, value = divmod(code, _UNIT)
        chars.append(chr(value - 1))
    return "".join(reversed(chars))


def postings(chunks, rows, max_features):
    """Recompute corpus-wide DF and norms from per-chunk counts after every change."""
    offsets = np.cumsum([0] + [len(row) for row in rows])
    data = np.concatenate(rows) if rows else np.empty(0, dtype=_RECORD)
    keys, inverse, df = np.unique(data["gram"], return_inverse=True, return_counts=True)
    order = np.argsort(-df, kind="stable")
    if max_features and len(order) > max_features:
        # Keep legacy vocabulary membership even at a tied document-frequency cutoff.
        # The old loop visited documents in order and iterated set(grams) within each.
        cutoff = df[order[max_features - 1]]
        keep = list(order[df[order] > cutoff])
        needed = max_features - len(keep)
        tied = np.flatnonzero(df == cutoff)
        first = np.full(len(keys), len(data), dtype=np.int64)
        np.minimum.at(first, inverse, np.arange(len(data)))
        tied = tied[np.argsort(first[tied])]
        boundary = np.searchsorted(offsets, first[tied[needed - 1]], side="right") - 1
        keep.extend(tied[first[tied] < offsets[boundary]])
        last = tied[(first[tied] >= offsets[boundary]) & (first[tied] < offsets[boundary + 1])]
        from .kb_rag import _char_ngrams
        by_text = {_decode(int(keys[i])): i for i in last}
        keep.extend(by_text[g] for g in set(_char_ngrams(chunks[boundary].text[:2000])) if g in by_text)
        order = np.asarray(keep[:max_features], dtype=np.int64)
    vocab = {_decode(int(keys[i])): j for j, i in enumerate(order)}
    idf = (np.log((1. + len(chunks)) / (1. + df[order])) + 1.).astype(np.float32)
    lookup = np.full(len(keys), -1, dtype=np.int32)
    lookup[order] = np.arange(len(order))
    columns = lookup[inverse]
    mask = columns >= 0
    counts = data["count"][mask].astype(np.float64)
    indices = columns[mask]
    starts = np.cumsum(np.r_[0, mask.astype(np.int32)])[offsets]
    matrix = csr_matrix((counts, indices, starts), shape=(len(chunks), len(order)))
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    matrix.data = ((1. + np.log(counts)) / np.repeat(np.maximum(norms, 1.), np.diff(starts))
                   * idf[indices])
    return vocab, idf, matrix.tocsc()


def _tokens(text):
    for token in re.findall(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+", text.lower()):
        if token.isascii() or len(token) == 1:
            yield token
        else:
            for i in range(len(token) - 1):
                yield token[i:i+2]


class LexicalStore:
    """One SQLite snapshot per corpus and permission scope. Readers check the version."""

    def __init__(self, root, purpose, literature_only, version):
        scope = hashlib.sha256(f"{root}\0{purpose}\0{literature_only}".encode()).hexdigest()
        self.path = _CACHE / (scope[:32] + ".sqlite3")
        self.version = version
        self.stats = {}
        self.chunk_ids = {}

    def sync(self, chunks):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=20)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS snapshot(version TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS vectors(id INTEGER PRIMARY KEY, "
                       "cid TEXT UNIQUE, counts BLOB, digest BLOB)")
            db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS papers USING fts5(body)")
            existing = {cid: rid for rid, cid in db.execute("SELECT id,cid FROM vectors")}
            # Offsets and the source hash can change for every chunk after one edit.
            # Reuse only token data. Always resolve back to the current citation.
            occurrences = Counter()
            self.chunk_ids = {}
            for chunk in chunks:
                digest = hashlib.sha256((chunk.doc + "\0" + chunk.text).encode()).hexdigest()
                occurrences[digest] += 1
                self.chunk_ids[f"{digest}:{occurrences[digest]}"] = chunk.chunk_id
            removed = existing.keys() - self.chunk_ids.keys()
            for cid in removed:
                db.execute("DELETE FROM papers WHERE rowid=?", (existing[cid],))
                db.execute("DELETE FROM vectors WHERE id=?", (existing[cid],))
            rows = []
            rebuilt = 0
            for cid, chunk in zip(self.chunk_ids, chunks, strict=True):
                if cid in existing:
                    raw, digest = db.execute("SELECT counts,digest FROM vectors WHERE id=?",
                                             (existing[cid],)).fetchone()
                    if hashlib.sha256(cid.encode() + raw).digest() == digest:
                        rows.append(np.frombuffer(raw, dtype=_RECORD))
                        continue
                    db.execute("DELETE FROM papers WHERE rowid=?", (existing[cid],))
                    db.execute("DELETE FROM vectors WHERE id=?", (existing[cid],))
                row = term_counts(chunk.text)
                raw = row.tobytes()
                rid = db.execute("INSERT INTO vectors(cid,counts,digest) VALUES(?,?,?)",
                                 (cid, raw, hashlib.sha256(cid.encode() + raw).digest())).lastrowid
                db.execute("INSERT INTO papers(rowid,body) VALUES(?,?)",
                           (rid, " ".join(_tokens(chunk.text[:2000]))))
                rows.append(row)
                rebuilt += 1
            if db.execute("SELECT version FROM snapshot").fetchone() != (self.version,):
                db.execute("DELETE FROM snapshot")
                db.execute("INSERT INTO snapshot VALUES(?)", (self.version,))
            self.stats = dict(reused=len(rows)-rebuilt, rebuilt=rebuilt, removed=len(removed))
            return rows

    def bm25(self, query, limit):
        terms = list(dict.fromkeys(_tokens(query[:2000])))[:128]
        if not terms or limit <= 0:
            return []
        expr = " OR ".join(f'"{term}"' for term in terms)
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
                db.execute("BEGIN")
                if db.execute("SELECT version FROM snapshot").fetchone() != (self.version,):
                    return []
                # Materialise only the bounded FTS head before joining the blob table.
                return [self.chunk_ids[cid] for cid, in db.execute(
                    "WITH top AS MATERIALIZED (SELECT rowid AS rid, rank AS score FROM papers "
                    "WHERE papers MATCH ? ORDER BY rank LIMIT ?) "
                    "SELECT cid FROM top JOIN vectors ON vectors.id=top.rid ORDER BY score, rid",
                    (expr, limit)) if cid in self.chunk_ids]
        except sqlite3.Error as exc:
            _LOG.warning("BM25 index unavailable, using lexical baseline: %s", exc)
            return []


def snapshot_rows(root, purpose, literature_only, version, chunks):
    store = LexicalStore(root, purpose, literature_only, version)
    try:
        return store, store.sync(chunks)
    except (OSError, sqlite3.Error, ValueError) as exc:
        _LOG.warning("Local index unavailable, rebuilding from validated chunks: %s", exc)
        return None, None
