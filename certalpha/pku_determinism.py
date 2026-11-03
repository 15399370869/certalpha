# -*- coding: utf-8 -*-
"""Deterministic execution contract for PKU models."""
from __future__ import annotations

import hashlib
import json
import os


CONTRACT_VERSION = "pku-csmar-determinism-v1"
THREAD_ENV = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
}
LGBM_DETERMINISM = {
    "num_threads": 1, "deterministic": True, "force_col_wise": True,
    "seed": 42, "feature_fraction_seed": 42, "bagging_seed": 42,
    "data_random_seed": 42,
}
CATBOOST_DETERMINISM = {
    "thread_count": 1, "random_seed": 42, "allow_writing_files": False,
}
RIDGE_DETERMINISM = {
    "solver": "chunked-normal-equations-float64", "seed": 42,
    "huber_irls_iters": 1, "randomness": "none",
}


def apply_thread_env(environ=None):
    env = os.environ if environ is None else environ
    env.update(THREAD_ENV)
    return env


def check_thread_env(environ=None):
    env = os.environ if environ is None else environ
    return [f"{key}={env.get(key)!r} != {value!r}"
            for key, value in THREAD_ENV.items() if env.get(key) != value]


def contract_dict() -> dict:
    return {"schema": "certalpha-pku-determinism-v1",
            "contract_version": CONTRACT_VERSION, "thread_env": THREAD_ENV,
            "lgbm": LGBM_DETERMINISM, "catboost": CATBOOST_DETERMINISM,
            "ridge": RIDGE_DETERMINISM}


def contract_sha256() -> str:
    payload = json.dumps(contract_dict(), sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

