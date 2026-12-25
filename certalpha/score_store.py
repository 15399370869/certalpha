"""Multi-strategy score matrices, bounded row groups and independent method lookup."""
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


_TAG = b"certalpha.scores.v1"


def write_scores(path, scores):
    path = Path(path)
    keys = list(scores)
    if not keys or not all(isinstance(k, str) for k in keys):
        raise ValueError("expected named scores")
    first = scores[keys[0]]
    if not isinstance(first.index, pd.DatetimeIndex) or not first.index.is_unique or first.empty:
        raise ValueError("expected unique score dates")
    if not first.columns.is_unique or not all(isinstance(c, str) for c in first.columns):
        raise ValueError("expected unique security codes")
    frames = []
    for key in keys:
        frame = scores[key]
        if not frame.index.identical(first.index) or not frame.columns.identical(first.columns):
            raise ValueError("method axes differ")
        if not frame.dtypes.equals(first.dtypes):
            raise ValueError("method dtypes differ")
        frames.append(frame)
    stacked = pd.concat(frames, keys=keys, names=["__method__", first.index.name])
    table = pa.Table.from_pandas(stacked, preserve_index=True)
    metadata = dict(table.schema.metadata)
    # Tiny groups repeat one footer record per stock per strategy. Coalesce
    # short histories, while keeping the decoded group near 1K trading rows.
    group_size = min(len(keys), max(1, 1024 // len(first)))
    metadata[_TAG] = json.dumps({"keys": keys, "group_size": group_size, "rows": len(first)}).encode()
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        pq.write_table(table.replace_schema_metadata(metadata), tmp, compression="zstd",
                       compression_level=3, row_group_size=len(first)*group_size)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_scores(path, method=None):
    with pq.ParquetFile(path) as reader:
        metadata = reader.schema_arrow.metadata or {}
        if _TAG not in metadata:
            legacy = reader.read().to_pandas()
            if not isinstance(legacy.columns, pd.MultiIndex) or legacy.columns.nlevels != 2:
                raise ValueError("invalid legacy score schema")
            return legacy if method is None else legacy[method]
        directory = json.loads(metadata[_TAG])
        keys, size, rows = (directory[k] for k in ("keys", "group_size", "rows"))
        if (size <= 0 or rows <= 0 or len(set(keys)) != len(keys)
                or reader.num_row_groups != (len(keys)+size-1)//size):
            raise ValueError("invalid score directory")
        if method is not None and method not in keys:
            raise KeyError(method)
        matrices = {}
        if method is None:
            block = reader.read().to_pandas()
            selected = keys
        else:
            group = keys.index(method) // size
            block = reader.read_row_group(group).to_pandas()
            selected = keys[group*size:(group+1)*size]
        if block.index.names[0] != "__method__" or len(block) != rows*len(selected):
            raise ValueError("invalid score dimensions")
        for i, key in enumerate(selected):
            data = block.iloc[i*rows:(i+1)*rows]
            if not (data.index.get_level_values(0) == key).all():
                raise ValueError("method index mismatch")
            if method is None or key == method:
                matrices[key] = data.droplevel(0)
        return matrices[method] if method is not None else pd.concat(matrices, axis=1)
