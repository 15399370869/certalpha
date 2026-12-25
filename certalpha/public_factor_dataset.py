"""Verified read adapter for isolated public-factor D2 development inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .public_factor_catalog import file_sha, json_sha


class PublicFactorDataset:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / 'feature_manifest.json').read_text(encoding='utf-8'))
        body = {k: v for k, v in self.manifest.items() if k != 'manifest_sha256'}
        if self.manifest.get('manifest_sha256') != json_sha(body) or self.manifest.get('status') != 'READY_DEVELOPMENT_INPUTS':
            raise ValueError('public factor manifest is incomplete or has changed')
        if self.manifest['date_range'][1] >= self.manifest['holdout_start']:
            raise ValueError('public factor inputs reach sealed holdout')
        self.entries = {entry['feature_id']: entry for entry in self.manifest['features']}

    def _read(self, entry):
        path = (self.root / entry['path']).resolve()
        if not path.is_relative_to(self.root) or file_sha(path) != entry['sha256']:
            raise ValueError('public factor artifact hash/path mismatch')
        frame = pd.read_parquet(path)
        if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_unique or not frame.columns.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError('invalid public factor panel axes')
        if frame.index.empty or frame.index[-1] >= pd.Timestamp(self.manifest['holdout_start']):
            raise ValueError('public factor artifact reaches holdout')
        return frame

    def rows(self, start, end, feature_ids=None, *, training=False):
        """Return (X, y|None); prediction rows never depend on future-label availability.

        Call per date block for large universes. Feature selection and model fitting
        must be confined to each training fold. This adapter does not certify a model.
        """
        if pd.Timestamp(start) > pd.Timestamp(end) or pd.Timestamp(end) >= pd.Timestamp(self.manifest['holdout_start']):
            raise ValueError('invalid development date range')
        names = list(self.entries) if feature_ids is None else list(feature_ids)
        if not names or len(set(names)) != len(names) or set(names) - set(self.entries):
            raise ValueError('unknown or duplicate feature IDs')
        eligible = self._read(self.manifest['eligibility']).loc[start:end]
        if eligible.empty:
            raise ValueError('empty requested dates')
        axes = (eligible.index, eligible.columns)
        flattened = {}
        for name in names:
            frame = self._read(self.entries[name])
            if not frame.columns.equals(axes[1]) or not eligible.index.isin(frame.index).all():
                raise ValueError('feature axes differ from eligibility')
            values = frame.loc[axes[0]].to_numpy(dtype=np.float32)
            flattened[name] = np.nan_to_num(values, nan=0., posinf=0., neginf=0.).ravel()
        index = pd.MultiIndex.from_product(axes, names=['datetime', 'instrument'])
        X = pd.DataFrame(flattened, index=index)
        current_mask = eligible.to_numpy(dtype=bool).ravel()
        if not training:
            return X.loc[current_mask], None
        label_frame = self._read(self.manifest['label'])
        if not label_frame.columns.equals(axes[1]) or not eligible.index.isin(label_frame.index).all():
            raise ValueError('label axes differ from features')
        label = pd.Series(label_frame.loc[axes[0]].to_numpy(dtype=np.float32).ravel(), index=index, name='label')
        mask = current_mask & np.isfinite(label.to_numpy())
        return X.loc[mask], label.loc[mask]
