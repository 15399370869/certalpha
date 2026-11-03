"""Seeded index replay and explicit completeness evidence (no backward inference)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pandas as pd

EXPECTED_MEMBERS = {"000300": 300, "000852": 1000, "000510": 500}


def _bound_path(base, relative):
    base = Path(base).resolve()
    relative = Path(relative)
    path = (base / relative).resolve()
    if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(base):
        raise ValueError('snapshot source path escape')
    return path


def load_snapshot(directory, index_code, first_date):
    """Choose the latest source-bound snapshot known by the first requested day.

    Snapshot semantics: complete membership at effective_date CLOSE. Events on
    that date are already included; replay only subsequent events. Payload has
    index_code, effective_date, available_date, members, source_file,
    source_sha256, provider_version. Paths are relative to the snapshot JSON.
    """
    candidates = []
    directory = Path(directory)
    registry_path = directory / 'active_registry_v3.json'
    entries = None
    registry_hash = None
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding='utf8'))
        if registry.get('schema') != 'active-index-snapshots/v3':
            raise ValueError('unknown snapshot registry schema')
        if index_code in registry['indices']:
            entries = [e for e in registry['snapshots'] if e['index_code'] == index_code]
            registry_hash = hashlib.sha256(registry_path.read_bytes()).hexdigest()
    paths = ([( _bound_path(directory, e['path']), e['sha256']) for e in entries]
             if entries is not None else [(p, None) for p in sorted(directory.glob(f'{index_code}_*.json'))])
    for path, expected_hash in paths:
        if expected_hash and hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError('active snapshot hash mismatch')
        item = json.loads(path.read_text(encoding="utf-8"))
        if str(item["index_code"]).zfill(6) != index_code:
            raise ValueError(f"snapshot index mismatch: {path}")
        if max(pd.Timestamp(item["available_date"]), pd.Timestamp(item["effective_date"])) > pd.Timestamp(first_date):
            continue
        source = _bound_path(path.parent, item["source_file"])
        if not item.get("provider_version") or hashlib.sha256(source.read_bytes()).hexdigest() != item["source_sha256"]:
            raise ValueError(f"snapshot source/version invalid: {path}")
        for supporting in item.get("supporting_sources", []):
            bound = _bound_path(path.parent, supporting["source_file"])
            if hashlib.sha256(bound.read_bytes()).hexdigest() != supporting["source_sha256"]:
                raise ValueError(f"snapshot correction source changed: {path}")
        if item.get('source_format') == 'membership-json/v1':
            payload = json.loads(source.read_text(encoding='utf8'))
            if (payload['index_code'] != item['index_code'] or
                    payload['effective_date'] != item['effective_date'] or
                    sorted(payload['members']) != sorted(item['members'])):
                raise ValueError('snapshot members differ from bound source')
        item["snapshot_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        if registry_hash:
            item['active_registry_sha256'] = registry_hash
        candidates.append(item)
    return max(candidates, key=lambda s: s["effective_date"]) if candidates else None


def replay_membership(dates, codes, events, index_code, snapshot=None):
    dates = pd.DatetimeIndex(dates)
    codes = [str(c).zfill(6) for c in codes]
    if dates.empty or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("membership dates must be nonempty, unique and increasing")
    if len(set(codes)) != len(codes):
        raise ValueError("duplicate membership columns")
    expected = EXPECTED_MEMBERS.get(index_code)
    members = set()
    start = None
    if snapshot is not None:
        if str(snapshot["index_code"]).zfill(6) != index_code:
            raise ValueError("snapshot index mismatch")
        start = pd.Timestamp(snapshot["effective_date"])
        if max(start, pd.Timestamp(snapshot["available_date"])) > dates[0]:
            raise ValueError("snapshot was not available by first requested date")
        normalized = [str(c).zfill(6) for c in snapshot["members"]]
        members = set(normalized)
        if len(members) != len(normalized) or (expected and len(members) != expected):
            raise ValueError("snapshot is not a complete unique constituent list")
    ev = events.copy()
    ev["dt"] = pd.to_datetime(ev["dt"])
    ev = ev[ev["dt"] <= dates[-1]]
    if start is not None:
        ev = ev[ev["dt"] > start]
    if not ev["Chgsmp04"].isin([1, 2]).all() or ev["dt"].isna().any():
        raise ValueError("unknown membership event kind/date")
    ev = ev.drop_duplicates(["dt", "code", "Chgsmp04"])
    if ev.duplicated(["dt", "code"]).any():
        raise ValueError("conflicting same-day membership events")
    groups = iter(ev.sort_values("dt").groupby("dt", sort=True))
    pending = next(groups, None)
    mask = pd.DataFrame(False, index=dates, columns=codes)
    daily = []
    event_errors = []
    for day in dates:
        while pending is not None and pending[0] <= day:
            group = pending[1]
            removed = set(group.loc[group.Chgsmp04.eq(2), 'code'])
            added = set(group.loc[group.Chgsmp04.eq(1), 'code'])
            if snapshot is not None and (removed-members or added & (members-removed)):
                event_errors.append({'date':pending[0].date().isoformat(),
                    'remove_absent':sorted(removed-members),
                    'add_existing':sorted(added & (members-removed))})
            members.difference_update(group.loc[group.Chgsmp04.eq(2), "code"])
            members.update(group.loc[group.Chgsmp04.eq(1), "code"])
            pending = next(groups, None)
        covered = members.intersection(codes)
        mask.loc[day, sorted(covered)] = True
        daily.append({"date": day.date().isoformat(), "reconstructed_members": len(members),
                      "panel_members": len(covered), "expected_members": expected,
                      "missing_panel_codes": sorted(members.difference(codes)),
                      "coverage": len(covered) / expected if expected else None})
    complete = snapshot is not None and not event_errors and all(
        r["reconstructed_members"] == expected and not r["missing_panel_codes"] for r in daily)
    verified = complete and snapshot.get("historical_publication_verified") is True
    audit = {"schema": "certalpha.universe-coverage/v1", "index_code": index_code,
             "status": ("COMPLETE_SOURCE_BOUND" if verified else
                        "COMPLETE_RECONSTRUCTED" if complete else "INCOMPLETE"),
             "membership_complete": complete, "historical_publication_verified": verified,
             "initial_snapshot": snapshot, "daily": daily,
             "event_integrity_errors": event_errors,
             "reason": None if complete else "missing seed, event integrity error, cardinality gap, or missing market columns",
             "future_removals_used_to_infer_initial_members": False}
    audit['snapshot_content_acceptance'] = snapshot.get('acceptance') if snapshot else None
    audit['requested_range'] = {'start':dates[0].date().isoformat(), 'end':dates[-1].date().isoformat()}
    audit['all_fields_pit_certified'] = False
    mask.attrs["universe_coverage"] = audit
    return mask
