import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from certalpha import trial_ledger as tl
from certalpha.ledger_review import attach_evidence, review_summary


@pytest.fixture
def journal(tmp_path, monkeypatch):
    path = tmp_path / "trial_events.jsonl"
    monkeypatch.setattr(tl, "TRIAL_EVENTS_FILE", str(path))
    monkeypatch.setattr(tl, "TRIAL_LEDGER_FILE", str(tmp_path / "trial_ledger.json"))
    return path


def entry(ident, score=None, **extra):
    row = dict(trial_id=ident, factor_id="A", protocol_hash="p", ast_hash="a",
               event_type="process_entry")
    if score is not None:
        row.update(icir=score, event_type="icir_observed")
    return json.dumps({**row, **extra}) + "\n"


def test_trace_filters_without_repair(journal):
    raw = ("\n" + entry(1) + entry(2, ast_hash="b") + entry(3, protocol_hash="x")
           + entry(4, factor_id="B") + entry(5, campaign_id="y") + entry(6, .23, campaign_id="z")
           + entry(7)).encode()
    journal.write_bytes(raw)
    trace, = tl.audit(trace=True)["unresolved_observations"]
    assert trace["line"] == 7 and trace["reason"] == "single_candidate"
    candidate, = trace["candidates"]
    assert candidate["trial_id"] == 1 and candidate["line"] == 2
    assert "campaign_id" in candidate["missing"]
    assert tl.read_icir_series() == []
    assert tl.read_count() == 6 and journal.read_bytes() == raw
    assert not Path(tl.TRIAL_LEDGER_FILE).exists()


@pytest.mark.parametrize("parents,reason", [
    (entry(1) + entry(1,.23), "already_observed"),
    (entry(1) + entry(2), "multiple_candidates"),
    (entry(1,ast_hash=""), "no_candidate"),
    (entry(1,code_manifest_hash="old"), "no_candidate"),
])
def test_ambiguity_and_missing_scope(journal, parents, reason):
    journal.write_text(parents + entry(9,.23,code_manifest_hash="new"))
    trace, = tl.audit(trace=True)["unresolved_observations"]
    assert trace["reason"] == reason
    assert trace["binding_status"] == "unresolved"


def test_result_corroboration_never_uses_global_count(journal):
    journal.write_text(entry(1) + entry(9, .23))
    traces = tl.audit(trace=True)["unresolved_observations"]
    evidence = journal.with_name("history.jsonl")
    row = dict(runId="A", n_trials=9, metrics={"icir":.23})
    evidence.write_text("".join(json.dumps(r)+"\n" for r in [
        row, dict(row,demo=True), dict(row,ast_hash="wrong"), dict(row,metrics={"icir":.45})]))
    attach_evidence(traces, [evidence, journal])
    match, = traces[0]["evidence"]
    assert match["line"] == 1 and match["trial_id"] is None
    assert traces[0]["binding_status"] == "unresolved"
    assert "icir" not in str(review_summary(traces))
    assert tl.read_icir_series() == []


def test_trace_rejects_reconcile(journal):
    journal.write_text(entry(1))
    result = subprocess.run([sys.executable, "-B", "scripts/audit_trial_ledger.py",
                             "--directory", str(journal.parent), "--trace", "--reconcile"],
                            cwd=Path(__file__).resolve().parents[1],
                            env=dict(os.environ,CERTALPHA_LOCKS=str(journal.parent)),
                            capture_output=True)
    assert result.returncode == 2 and b"read-only" in result.stderr
    assert not Path(tl.TRIAL_LEDGER_FILE).exists()


def test_summary_omits_private_payloads(journal):
    from scripts.workspace_server import _trial_summary
    journal.write_text(entry(1) + entry(9,.23,model_meta={"private":"hidden"}))
    state = _trial_summary()["reconciliation"]
    assert state["review"]["rows"][0]["candidates"][0]["trial_id"] == 1
    assert "hidden" not in str(state) and "0.23" not in str(state)
    assert "unresolved_observations" not in state
