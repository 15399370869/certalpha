"""Content-bound, process-local storage for interactive research. Never cache a live account."""
from collections import OrderedDict
from hashlib import file_digest, sha256
import json
from copy import deepcopy
import os
from pathlib import Path
from threading import RLock

import pandas as pd


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), default=str).encode()).hexdigest()


class FrameCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.lock = RLock()
        self.entries = OrderedDict()
        self.size = 0

    def get(self, key):
        with self.lock:
            if key not in self.entries:
                return None
            self.entries.move_to_end(key)
            frame, metadata, _ = self.entries[key]
            return frame.copy(), deepcopy(metadata)

    def put(self, key, frame, metadata=None):
        # Object columns (e.g. industry) need deep sizing. Drop arbitrary frame attrs.
        frame = pd.DataFrame(frame, copy=False)
        cost = int(frame.memory_usage(deep=True).sum()) + len(json.dumps(metadata, default=str).encode())
        if cost > self.capacity:
            return
        with self.lock:
            if key in self.entries:
                self.size -= self.entries.pop(key)[2]
            while self.size + cost > self.capacity:
                self.size -= self.entries.popitem(last=False)[1][2]
            self.entries[key] = (frame.copy(), deepcopy(metadata), cost)
            self.size += cost


PANELS = FrameCache(384 << 20)
FACTORS = FrameCache(192 << 20)


def source_key(query):
    """Hash actual inputs, including supplements. A supplier manifest alone cannot detect revisions."""
    from . import csmar_loader as c, index_pit_v1 as v, pit_data
    from . import financial_date_supplements as supplements, limit_status_rulings as limits
    from . import state_rulings, historical_acceptance_policy, adjustment_quarantine
    from .factor_contract import CSMAR_FINANCE_FIELDS, CSMAR_DERIVED_FIELDS

    start, end = int(query["start"][:4]), int(query["end"][:4])
    fields = set(query["fields"])
    universe = query["universe"]
    pinned = universe not in c._UNIVERSE_INDEX
    root = Path(c.CSMAR_DIR)
    files = {root / "manifest.json", supplements.REGISTRY, limits.REGISTRY,
             state_rulings.REGISTRY, historical_acceptance_policy.POLICY}
    files.update(Path(__file__).with_name(name + ".py") for name in (
        "pit_data", "pit_sources", "index_pit_v1", "industry_pit", "csmar_loader",
        "financial_temporal_guard", "financial_date_supplements", "limit_status_rulings",
        "state_rulings", "historical_acceptance_policy", "production_anomalies",
        "csmar_limit_guard", "adjustment_quarantine", "field_semantics", "factor_contract",
        "multifactor_comparison", "multifactor_diagnostics", "multifactor_synth",
        "multifactor_contract", "factor_exposure", "panel_loader", "orchestrator",
        "research_cache", "universe_coverage", "spec"))
    tables = {"AF_Co", "SPT_LTDSTACHG"}
    version = "v1.2" if universe.startswith(v.PREFIX12) else "v1.1"
    prefix, revision_root, pin = v.revision(version)
    if universe != "all":
        info = v.snapshot(version)
        code = v.POOLS[universe.removeprefix(prefix)][0] if pinned else c._UNIVERSE_INDEX[universe]
        files.add(v.BASE / "v1" / (code + ".parquet"))
    if pinned:
        files.update(root / name for name in info["identity"])
        files.update(v.ORIGINAL / "market" / name for name in info["market"]
                     if start <= int(Path(name).stem) <= end)
        for field in fields | set(v.CORE):
            if field + ".npy" in info["finance"]:
                folder = revision_root / "core" if field in info["overrides"] else v.ORIGINAL / "periods"
                files.add(folder / (field + ".npy"))
    else:
        # Industry source may use a different root on a deployed workspace.
        industry_root = Path(os.environ.get("CERTALPHA_CSMAR_DIR") or "data_csmar")
        if not industry_root.is_dir():
            industry_root = Path(__file__).resolve().parents[1] / "data_csmar"
        files.update((industry_root / "STK_INDUSTRYCLASS").glob("*.parquet"))
        tables.add("TRD_Dalyr")
        if fields & {"is_st", "is_suspended", "is_tradable"}:
            tables.add("LIQ_SUSPENSION")
        if "is_st" in fields:
            tables.add("STK_MKT_DALYR")
            # ST reconciliation may need external ruling documents.
            return None
        for rule in json.loads(limits.REGISTRY.read_bytes())["rows"]:
            if start <= int(rule["date"][:4]) <= end:
                files.update(limits.ROOT / entry["path"] for entry in rule["sources"])
        if fields & (CSMAR_FINANCE_FIELDS | CSMAR_DERIVED_FIELDS):
            tables.update({"FIN_PreDisclosure", "FS_Combas", "FS_Comins", "FS_Comscfd"})
            for rule in json.loads(supplements.REGISTRY.read_bytes())["rows"]:
                files.add(supplements.ROOT / rule["source_pdf_path"])
    for table in tables:
        for path in (root / table).glob("*.parquet"):
            year = path.stem.split("_")[0]
            if table == "TRD_Dalyr" and len(year) == 4 and year.isdigit() and not start <= int(year) <= end:
                continue
            files.add(path)
    bindings = []
    for path in sorted(files):
        with path.open("rb") as stream:
            bindings.append((str(path), file_digest(stream, "sha256").hexdigest()))
    return digest([query, bindings, v.PIN, pin, c.CURRENT, pit_data.contract_hash(),
                   adjustment_quarantine.adjustment_policy_metadata(), pd.__version__])


def reusable_panel(loader, query, enabled, lookup):
    from . import pit_data
    from types import SimpleNamespace
    if not enabled or loader is not pit_data.get_panel or loader.__module__ != pit_data.__name__:
        return loader(**query), None, False
    def fingerprint():
        try:
            return source_key(query)
        except (OSError, ValueError, KeyError):
            # A missing binding must never turn into a cache hit. Use normal validation.
            return None
    key = fingerprint()
    if key:
        result = lookup(key)
        if result is not None:
            return None, key, result
    hit = PANELS.get(key) if key else None
    if hit is not None:
        return SimpleNamespace(data=hit[0], metadata=hit[1]), key, True
    panel = loader(**query)
    if key:
        if fingerprint() != key:
            raise ValueError("研究窗口加载期间数据版本发生变化，请重试")
        PANELS.put(key, panel.data, panel.metadata)
    return panel, key, False
