"""Prospective observation ledger; records are not proof of valid factor returns.

This deliberately does not promote evidence or bypass confirmation gates. The
caller must supply the real signal artifact; this module cannot prove that its
inputs were available on time or that a clock has not been manipulated.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


class TrackingError(ValueError):
    pass


def _bytes(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _now():
    return datetime.now(timezone.utc)


def _date(value):
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() != value:
            raise ValueError()
        return parsed
    except (TypeError, ValueError):
        raise TrackingError("date must be ISO YYYY-MM-DD") from None


def _write_new(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(_bytes(obj) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def freeze(directory, contract):
    """Freeze an explicit, complete contract before its prospective start date."""
    required = ("candidate_id", "expression", "hypothesis", "expected_direction",
                "universe", "data_source", "label_definition", "signal_timing",
                "entry_time", "exit_time", "preprocessing", "cost_tradability",
                "metrics_thresholds", "failure_criteria", "trial_budget",
                "code_sha256", "protocol_sha256", "data_policy", "start_date",
                "end_date", "random_seed")
    if not isinstance(contract, dict):
        raise TrackingError("contract must be an object")
    missing = [k for k in required if k not in contract or contract[k] in (None, "", [], {})]
    if missing:
        raise TrackingError("missing contract fields: " + ", ".join(missing))
    if contract["data_source"] != "CSMAR":
        raise TrackingError("only CSMAR is supported")
    if contract["signal_timing"] != "after_close":
        raise TrackingError("only after_close capture is supported")
    for key in ("code_sha256", "protocol_sha256"):
        value = contract[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise TrackingError(f"invalid {key}")
    now = _now()
    today = now.astimezone(ZoneInfo("Asia/Shanghai")).date()
    start, end = _date(contract["start_date"]), _date(contract["end_date"])
    if start <= today or end < start:
        raise TrackingError("start must be after registration day and end >= start")
    if contract["expected_direction"] not in ("positive", "negative"):
        raise TrackingError("direction must be positive or negative")
    if type(contract["trial_budget"]) is not int or contract["trial_budget"] != 1:
        raise TrackingError("this ledger supports exactly one frozen candidate")
    envelope = {"schema": "certalpha.prospective-contract/v1", "registered_at_utc": now.isoformat(),
                "contract": contract, "contract_sha256": _sha(_bytes(contract)),
                "status": "REGISTERED_UNVERIFIED", "historical_evaluation": "NOT_ESTABLISHED"}
    _write_new(Path(directory) / "contract.json", envelope)
    return envelope


def load_contract(directory):
    envelope = json.loads((Path(directory) / "contract.json").read_text(encoding="utf-8"))
    if envelope.get("schema") != "certalpha.prospective-contract/v1" or _sha(_bytes(envelope["contract"])) != envelope.get("contract_sha256"):
        raise TrackingError("contract content/hash mismatch")
    return envelope


def record_signal(directory, artifact, signal_date, data_max_date, code_sha256, protocol_sha256):
    """Copy a same-day JSON signal artifact into a write-once observation record.

    The data date and hashes are declarations, not authenticated provenance.
    Daily capture is not evidence of executable trading or statistical validity.
    """
    envelope = load_contract(directory)
    contract = envelope["contract"]
    now = _now()
    local_now = now.astimezone(ZoneInfo("Asia/Shanghai"))
    today = local_now.date()
    day, max_day = _date(signal_date), _date(data_max_date)
    if day != today or not (_date(contract["start_date"]) <= day <= _date(contract["end_date"])):
        raise TrackingError("only same-day signals inside the frozen window are accepted")
    if local_now.hour < 15:
        raise TrackingError("after-close capture cannot occur before 15:00 Shanghai time")
    if max_day > day:
        raise TrackingError("declared source date is in the future")
    if code_sha256 != contract["code_sha256"] or protocol_sha256 != contract["protocol_sha256"]:
        raise TrackingError("declared code/protocol does not match frozen contract")
    raw = Path(artifact).read_bytes()
    signals = json.loads(raw.decode("utf-8"))
    if not isinstance(signals, dict) or not signals:
        raise TrackingError("signal artifact must be a nonempty symbol-to-number object")
    if any(not isinstance(k, str) or not k or type(v) not in (int, float) or not math.isfinite(v) for k, v in signals.items()):
        raise TrackingError("invalid symbol or nonfinite signal")
    record = {"schema": "certalpha.prospective-signal/v1", "contract_sha256": envelope["contract_sha256"],
              "recorded_at_utc": now.isoformat(), "signal_date": signal_date,
              "declared_data_max_date": data_max_date, "artifact_sha256": _sha(raw),
              "declared_code_sha256": code_sha256, "declared_protocol_sha256": protocol_sha256,
              "signals": signals, "signals_sha256": _sha(_bytes(signals)),
              "status": "UNVERIFIED_OBSERVATION"}
    _write_new(Path(directory) / "signals" / (signal_date + ".json"), record)
    return record


def status(directory):
    """Summarize observations separately; never calculate or claim OOS performance."""
    envelope = load_contract(directory)
    observations = []
    for path in sorted((Path(directory) / "signals").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("contract_sha256") != envelope["contract_sha256"]
                or path.stem != record.get("signal_date")
                or _sha(_bytes(record.get("signals"))) != record.get("signals_sha256")):
            raise TrackingError("observation does not match contract/date")
        observations.append({"date": record["signal_date"], "status": record["status"]})
    return {"contract_sha256": envelope["contract_sha256"],
            "historical": {"status": "NOT_ESTABLISHED", "metrics": None},
            "prospective": {"status": "TRACKING_UNVERIFIED" if observations else "NOT_STARTED", "observations": observations, "metrics": None},
            "limitations": ["self-declared inputs and local clock are not independent evidence", "labels and evaluation are not implemented"]}
