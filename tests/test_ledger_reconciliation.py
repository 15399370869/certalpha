"""Tests use redirected ledgers, including spawned Windows workers."""
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from certalpha import trial_ledger as tl
from scripts import _ws_run_factor as worker


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("CERTALPHA_LOCKS",str(tmp_path))
    monkeypatch.setattr(tl,"LOCKS_DIR",str(tmp_path))
    monkeypatch.setattr(tl,"TRIAL_LEDGER_FILE",str(tmp_path/"trial_ledger.json"))
    journal = tmp_path/"trial_events.jsonl"
    monkeypatch.setattr(tl,"TRIAL_EVENTS_FILE",str(journal))
    monkeypatch.setattr(tl,"_protocol_hashes",lambda:{})
    return journal


def line(ident, fid, kind="process_entry", **kw):
    return (json.dumps(dict(trial_id=ident, factor_id=fid, event_type=kind, **kw))+"\n").encode()


def test_reconcile_preserves_raw_ids_and_excludes_backups(store):
    raw = line(8,"first")+line(8,"second")+line(8,"second","icir_observed",icir=.08)+line(2,"bad","propose_fail")
    store.write_bytes(raw)
    store.with_name("trial_events.pre_cleanup.jsonl.bak").write_bytes(line(35,"removed"))
    Path(tl.TRIAL_LEDGER_FILE).write_text('{"count":2}')
    state=tl.audit()
    assert (state["effective_count"],state["stored_count"],state["next_trial_id"])==(3,2,36)
    assert state["duplicate_ids"]==1 and state["unbound_observations"]==0
    rows=tl.read_events()
    assert rows[0]["trial_key"]!=rows[1]["trial_key"]==rows[2]["trial_key"]
    assert tl.increment("next")==36 and tl.read_count()==4
    assert store.read_bytes().startswith(raw)
    assert tl.audit()["checkpoint_current"]
    assert tl.sync_n_trials(2)==4
    with pytest.raises(tl.LedgerError):
        tl.append_observation("first",.01,trial_id=8)


def test_explicit_out_of_order_and_retry(store):
    ids=[tl.increment(factor_id=k,ast_hash=k,protocol_hash="proto",campaign_id="camp") for k in "ab"]
    for who, ident in zip("ba",ids[::-1]):
        tl.append_observation(who,.04,trial_id=ident)
        tl.append_observation(who,.04,trial_id=ident)
    a,b,obs_b,obs_a=tl.read_events()
    assert obs_a["trial_key"]==a["trial_key"] and obs_b["trial_key"]==b["trial_key"]
    assert obs_a["campaign_id"]=="camp" and obs_b["protocol_hash"]=="proto"
    for kw in ({},{"trial_id":ids[1]},{"trial_id":ids[0],"protocol_hash":"other"},{"trial_id":99}):
        with pytest.raises(tl.LedgerError):
            tl.append_observation("a",.04,**kw)
    with pytest.raises(tl.LedgerError):
        tl.append_observation("a",.03,trial_id=ids[0])
    assert tl.read_count()==2 and len(tl.read_events())==4


def test_synced_event_survives_checkpoint_failure(store,monkeypatch):
    tl.increment()
    def broken(*args): raise OSError("disk full")
    with monkeypatch.context() as ctx:
        ctx.setattr(tl,"_atomic_write_json",broken)
        with pytest.raises(tl.LedgerError,match="计数更新失败"):
            tl.increment()
    monkeypatch.setattr(tl,"_cached",None)
    assert tl.read_count()==2 and not tl.audit()["checkpoint_current"]
    assert tl.increment()==3 and tl.audit()["checkpoint_current"]
    store.write_bytes(store.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(tl.LedgerError,match="截断"):
        tl.increment()


def test_unavailable_lock_no_write(store,monkeypatch):
    @contextmanager
    def unavailable(*args,**kwargs):
        yield False
    monkeypatch.setattr(tl,"file_lock",unavailable)
    with pytest.raises(tl.LedgerError,match="锁超时"):
        tl.increment()
    assert not store.exists()


@pytest.mark.parametrize("corrupt",[b'{"trial_id":',b'{}\n',b'not json\n'])
def test_bad_tail_stops_new_attempt(store,corrupt):
    store.write_bytes(corrupt)
    with pytest.raises(tl.LedgerError):
        tl.increment()
    assert store.read_bytes()==corrupt


def test_damaged_counter_cannot_restart_from_zero(store):
    Path(tl.TRIAL_LEDGER_FILE).write_text('{')
    with pytest.raises(tl.LedgerError):tl.increment()
    assert not store.exists()


@pytest.mark.parametrize("phase",["attempt","observation"])
def test_worker_stops_before_queue_and_rejects_partial_metrics(store,monkeypatch,capsys,phase):
    from scripts.workspace_server import _parse_factor_worker_result
    from certalpha.status_model import classify_execution_outcome
    def broken(*args):raise OSError("storage unavailable")
    def run():
        if phase=="attempt":monkeypatch.setattr(tl._Journal,"append",broken)
        spec=SimpleNamespace(factor_id="x",params={})
        tid=worker._record_prescreen_trial(spec,"ph","ah")
        monkeypatch.setattr(tl._Journal,"append",broken)
        worker._record_prescreen_observation(spec,.2,"ph","ah",tid)
        pytest.fail("queue must not run")
    monkeypatch.setattr(worker,"main",run)
    code=worker.entrypoint()
    out=capsys.readouterr()
    assert code==4
    data=_parse_factor_worker_result(out.out,code)
    assert data["error_class"]=="TRIAL_LEDGER_ERROR" and data["evidence_state"]=="incomplete"
    assert not data["evaluated"] and "metrics" not in data
    result=classify_execution_outcome(legacy_status="failed",result=data)
    assert result.state=="infra_error" and not result.evaluated


def test_processes_cannot_steal_observations(store):
    code="""
import sys,time
from certalpha import trial_ledger as tl
for i in range(10):
    fid=sys.argv[1]+str(i)
    n=tl.increment(factor_id=fid,protocol_hash='p')
    time.sleep(0.01)
    tl.append_observation(fid,0.02,trial_id=n)
"""
    children=[subprocess.Popen([sys.executable,"-B","-c",code,str(i)],cwd=Path(__file__).resolve().parents[1],
                               env=dict(os.environ,CERTALPHA_LOCKS=str(store.parent))) for i in range(6)]
    assert [p.wait(timeout=90) for p in children]==[0]*6
    rows=tl.read_events()
    assert len(rows)==120 and tl.read_count()==60
    attempts={e["trial_id"]:e for e in rows if e["event_type"]=="trial"}
    assert set(attempts)==set(range(1,61))
    assert len({e["trial_key"] for e in rows})==60
    for e in rows:
        a=attempts[e["trial_id"]]
        assert (a["trial_key"],a["factor_id"])==(e["trial_key"],e["factor_id"])

def test_unresolved_observation_quarantined_and_reconciliation_idempotent(store):
    raw=line(8,"one")+line(8,"missing","icir_observed",icir=.99)
    store.write_bytes(raw)
    assert tl.audit()["unbound_observations"]==1
    assert tl.read_icir_series()==[]
    first=tl.reconcile_checkpoint()
    assert first["count"]==1 and first["high_water"]==8
    assert tl.reconcile_checkpoint()==first and store.read_bytes()==raw
    assert tl.increment()==9 and tl.read_count()==2


def test_queue_keeps_old_bytes_on_corruption(store):
    child = store.parent / "child"
    queue = worker._pending_file(child)
    queue.write_bytes(b'{"broken"')
    with pytest.raises(tl.LedgerError):worker._append_pending(child,{"ast_hash":"trial"})
    assert queue.read_bytes()==b'{"broken"'


def test_repeated_queue_submission_keeps_first_trial(store):
    child = store.parent / "child"
    for trial_id in (20,21):
        worker._append_pending(child,{"ast_hash":"abc","trial_id":trial_id})
    assert json.loads(worker._pending_file(child).read_bytes())["trial_id"]==20


def test_prior_observation_belongs_to_same_stage(store, monkeypatch):
    monkeypatch.setattr(worker, "_ast_hash", lambda expression: "same")
    for stage, score in (("exploration", .02), ("confirmatory", .07)):
        trial = tl.increment(event_type="process_entry", factor_id="a", trial_kind=stage, ast_hash="same")
        tl.append_observation("a", score, trial_id=trial)
    assert worker._check_duplicate("expr", "exploration")["last_icir"] == .02
    assert worker._check_duplicate("expr", "confirmatory")["last_icir"] == .07


@pytest.mark.parametrize("damage", ["duplicate", "nonfinite", "missing_key"])
def test_damaged_modern_observation_blocks_append(store, damage):
    trial = tl.increment(factor_id="a")
    tl.append_observation("a", .04, trial_id=trial)
    rows = tl.read_events()
    if damage == "duplicate":
        rows.append(rows[-1])
    elif damage == "nonfinite":
        rows[-1]["icir"] = float("inf")
    else:
        del rows[-1]["trial_key"]
    raw = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    store.write_bytes(raw)
    with pytest.raises(tl.LedgerError):
        tl.increment()
    assert store.read_bytes() == raw
