"""Read the candidate for the current market day and activate only a sealed ledger."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time

from .evaluation_protocol import content_hash
from .forward_daily_service import checked_active, exclusive, now, read, sha
from .forward_signal_timing import seal_allowed


def pending_candidate(active_path):
    path = Path(active_path).with_name("pending_forward.json")
    if not path.exists():
        return None
    pending = read(path)
    pointer = (path.parent / pending["pointer"]).resolve()
    candidate, _, campaign, contract = checked_active(pointer)
    if pending["contract_sha256"] != contract["sha256"]:
        raise ValueError("Pending forward contract changed")
    if read(active_path)["contract_sha256"] == contract["sha256"]:
        return None
    if sha(active_path) != pending["prior_active_sha256"]:
        raise ValueError("Active forward pointer changed since candidate registration")
    return pointer, candidate, campaign, contract


def promotion_ready(campaign, contract):
    day = contract["first_signal_date"]
    report = campaign/"state_admissions"/day/"latest.json"
    if not report.exists():
        return False
    admission = read(report)
    if (admission.get("day") != day or admission.get("account_contract_sha256") != contract["sha256"]
            or admission.get("frozen_validation") != "PASSED" or not admission.get("published")):
        return False
    bundle = campaign/"inbox"/day/"bundle.json"
    if not bundle.exists():
        return False
    with closing(sqlite3.connect((campaign/"accounts.sqlite3").as_uri()+"?mode=ro", uri=True)) as db:
        row = db.execute("SELECT receipt FROM inputs WHERE day=?", (day,)).fetchone()
        signals = db.execute("SELECT account,body FROM signals WHERE day=?", (day,)).fetchall()
    if row is None or len(signals) != contract["factor_count"]:
        return False
    receipt = json.loads(row[0])
    if (receipt["bundle_sha256"] != sha(bundle) or receipt["contract_sha256"] != contract["sha256"]
            or receipt["sha256"] != content_hash({k:v for k,v in receipt.items() if k!="sha256"})):
        return False
    from datetime import datetime
    if not seal_allowed(contract,day,datetime.fromisoformat(receipt["captured_at_utc"])):
        return False
    if {account for account, _ in signals} != {f["id"] for f in contract["factors"]}:
        return False
    for account, raw in signals:
        signal = json.loads(raw)
        if (signal["account"]!=account or signal["day"]!=day or signal["input_sha256"]!=receipt["sha256"]
                or signal["contract_sha256"]!=contract["sha256"]
                or signal["sha256"]!=content_hash({k:v for k,v in signal.items() if k!="sha256"})
                or not seal_allowed(contract, day, datetime.fromisoformat(signal["sealed_at_utc"]))):
            return False
    return True


def activate_sealed_candidate(active_path):
    active_path = Path(active_path)
    with exclusive(active_path.parent/"forward_activation.lock") as acquired:
        if not acquired:
            return False
        pending = pending_candidate(active_path)
        if pending is None:
            return False
        pointer, _, campaign, contract = pending
        if not promotion_ready(campaign, contract):
            return False
        payload = read(pointer)
        _, runtime, _, _ = checked_active(pointer)
        payload["campaign"] = os.path.relpath(campaign, active_path.parent)
        payload["runtime"] = os.path.relpath(runtime, active_path.parent)
        backup = active_path.with_name(f"active_before_forward_{time.time_ns()}.json")
        with backup.open("xb") as stream:
            stream.write(active_path.read_bytes())
        stage = active_path.with_name("active_forward.tmp")
        stage.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
        checked_active(stage)
        os.replace(stage,active_path)
        return True


def candidate_progress(active_path, day):
    pending = pending_candidate(active_path)
    if pending is None:
        return None
    _, _, campaign, contract = pending
    if contract["first_signal_date"] != day:
        return None
    report = campaign/"mcp_assembled"/day/"latest.json"
    result = read(report) if report.exists() else {}
    with exclusive(campaign/"after_close_service"/"service.lock") as idle:
        running = not idle
    return {"day":day,"running":running,"deadline_open":seal_allowed(contract,day,now()),
            "qualified":result.get("canonical_ready"),"expected":result.get("expected"),
            "remaining_jobs":result.get("complement_jobs"),"assembly_status":result.get("status")}
