import json

from certalpha import autoresearch_web as web
from certalpha.autoresearch_trace import attach_receipts, interval
from certalpha.search_evidence_journal import SearchEvidenceJournal, digest


def test_live_projection_distinguishes_missing_summary_and_aborted(tmp_path,monkeypatch):
    monkeypatch.setattr(web,"RUNS",tmp_path)
    monkeypatch.setattr(web,"_jobs",{})
    name="autoresearch_v2_trace"
    folder=tmp_path/name
    cid="trend-17-E/1"
    log=SearchEvidenceJournal(folder/"events.jsonl",binding=dict(tasks=["trend-17-E"],gate={"min_pairs":40},
        source={"panel":"panel_v1","files":{"hidden":"hash"},"endpoint":"private-url"}))
    log.append("ATTEMPT",dict(candidate_id=cid,model_request=False,available=1),{"eligible_edits":["window=10"]})
    log.append("PROPOSAL",dict(candidate_id=cid,parent_candidates=[]))
    result=web.detail(name)
    assert result["state"]=="unconfirmed" and "private-url" not in json.dumps(result)
    assert result["trace_protocol"]["gate"]["min_pairs"]==40
    assert "result" not in result["rows"][0]["trace"]
    log.append("RESULT",dict(candidate_id=cid,status="FAILED",phase="evaluation",error="ValueError"),
               {"queue_ms":0,"evaluation_ms":14.5})
    log.append("ABORT",dict(error="RuntimeError"))
    log.close()
    event=json.loads((folder/"events.jsonl").read_bytes().splitlines()[-2])
    assert event.pop("sha256")==digest(event)
    result=web.detail(name)
    assert result["state"]=="failed" and result["activity"][-1]["error"]=="RuntimeError"
    trace=result["rows"][0]["trace"]
    assert trace["eligible_edits"]==["window=10"] and trace["phase"]=="evaluation"
    assert trace["evaluation_ms"]==14.5 and trace["queue_ms"]==0 and trace["total_ms"]>=0
    assert interval("2026-12-11T16:00:00Z","2026-12-12T00:00:01+08:00")==1000
    assert interval(None,"invalid") is None


def test_receipts_bound_to_candidate_and_attempt(tmp_path):
    dest=tmp_path/"llm_audit"/"job"
    dest.mkdir(parents=True)
    identity=dict(requested_model="model-a",endpoint="never-share")
    binding=dict(model_task=dict(task_id="job",identity=identity))
    base=dict(task_id="job",attempt_id="bound",request_id="t/1",started_at_utc="2026-01-01T00:00:00Z",**identity)
    rows={"t/1":{"trace":{"requested":True}},"t/2":{"trace":{"requested":False}}}
    (dest/"a.started.json").write_text(json.dumps(dict(**base,status="STARTED")))
    attach_receipts(tmp_path,binding,rows)
    trace=rows["t/1"]["trace"]
    assert trace["receipt"]["state"]=="pending"
    receipt=dict(**base,finished_at_utc="2026-01-01T00:00:03Z",status="RESPONSE_RECEIVED",
                 returned_model="model-a",returned_model_status="matches",
                 provider_usage=dict(total_tokens=0),partial_response="private")
    (dest/"a.json").write_text(json.dumps(receipt))
    attach_receipts(tmp_path,binding,rows)
    assert trace["receipt"]["duration_ms"]==3000 and trace["receipt"]["tokens"]==0
    assert "private" not in json.dumps(rows) and "never-share" not in json.dumps(rows)
    assert "receipt" not in rows["t/2"]["trace"]
    receipt["attempt_id"]="other"
    (dest/"a.json").write_text(json.dumps(receipt))
    attach_receipts(tmp_path,binding,rows)
    assert trace["receipt"]=={"state":"unmatched"}
