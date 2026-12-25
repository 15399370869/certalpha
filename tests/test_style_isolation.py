"""Failure isolation for optional style analysis and workspace reports."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pandas as pd
import pytest

from certalpha import style_evidence as evidence


def test_calculation_and_backfill_import_without_study_modules():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
for name in ('research_comparison', 'research_comparison_v1',
             'comparison_style_horizon', 'comparison_diversity'):
    sys.modules['certalpha.' + name] = None
from certalpha.style_attribution import for_run
from scripts.backfill_style_attribution import replay
"""], cwd=Path(__file__).resolve().parents[1], check=True)


def test_daily_inputs_and_file_fingerprints(tmp_path):
    from certalpha.style_exposures import exposures
    import math

    days = pd.bdate_range("2023-01-03", periods=2)
    cap = tmp_path / "TRD_Dalyr" / "2023_01.parquet"
    ind = tmp_path / "STK_INDUSTRYCLASS" / "2023_01.parquet"
    for path in (cap, ind):
        path.parent.mkdir()
    pd.DataFrame(dict(Stkcd=["000001"], Trddt=["2023-01-03"], Dsmvosd=[12])).to_parquet(cap)
    pd.DataFrame(dict(Symbol=["000001"] * 2, IndustryClassificationID=["P0218"] * 2,
                      ImplementDate=["2023-01-02", "2023-01-04"],
                      IndustryCode=["110000", "220000"])).to_parquet(ind)
    size, industry, hashes = exposures(days, ["000001"], tmp_path)
    assert size.iloc[0, 0] == pytest.approx(math.log(12000))
    assert pd.isna(size.iloc[1, 0])
    assert industry["000001"].tolist() == ["11", "22"]
    assert hashes == {p.relative_to(tmp_path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (cap, ind)}


def test_failed_import_does_not_require_calculation_engine(monkeypatch):
    monkeypatch.setitem(sys.modules, "certalpha.style_attribution", None)
    result = evidence.for_run(None, {"universe_member": True}, [], None, {}, "csmar")
    assert result["status"] == "unavailable" and "ModuleNotFoundError" in result["reason"]


def test_unexpected_error_cannot_mask_process_cancellation(monkeypatch):
    from certalpha import style_attribution

    monkeypatch.setattr(style_attribution, "compute", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        evidence.for_run(None, {"universe_member": True}, [], None, {}, "csmar")


def test_failed_optional_calculation_preserves_worker_evidence(monkeypatch, capsys, request):
    from types import SimpleNamespace
    from test_portfolio_execution_layer import _panel
    from scripts import _ws_run_factor as worker
    from certalpha import style_attribution
    from certalpha.trade_journal import validate_journal

    scores, panel = _panel(95, 32)
    for field in ("open", "close", "volume", "amount", "high", "low"):
        for code in scores.columns:
            panel[field, code] = panel[field, code].astype(float)
    bundle = SimpleNamespace(panel=panel, open_=panel["open"], close=panel["close"],
                             codes=list(scores.columns), corporate_actions=[], universe_type="point_in_time")
    info = dict(universe="hs300", universe_type="point_in_time", source="synthetic",
                days=len(panel), stocks=len(scores.columns))
    monkeypatch.setattr(worker, "_real_panel", lambda **kw: (bundle, panel, info))
    monkeypatch.setattr(worker, "_fingerprints", lambda cfg: dict(code="a"*64, data="b"*64))
    for k in ("_live", "_record_prescreen_trial", "_record_prescreen_observation",
              "_append_pending", "_trial_count", "_check_duplicate"):
        monkeypatch.setattr(worker, k, Mock(return_value=None))
    monkeypatch.setattr(style_attribution, "exposures", Mock(side_effect=RuntimeError("fixture")))
    # The search registry adds a 64-character hash to the lock path. Avoid
    # long pytest node names in Windows sandbox temporary directories.
    scratch = TemporaryDirectory()
    request.addfinalizer(scratch.cleanup)
    folder = Path(scratch.name) / "isolated"
    folder.mkdir()
    monkeypatch.setattr(sys, "argv", ["worker", "--mode", "prescreen", "--workdir", str(folder),
                        "--name", "test", "--factor-id", "offline", "--expression", "rank(delay(close,20)/close)",
                        "--data-source", "csmar", "--universe", "hs300", "--start-date", str(panel.index[0])[:10],
                        "--end-date", str(panel.index[-1])[:10], "--factor-params-json", '{"direction":1}'])
    worker.main()
    result = json.loads(capsys.readouterr().out.split("##WS_RESULT## ")[-1])
    assert result["style_attribution"]["status"] == "unavailable"
    assert "RuntimeError" in result["style_attribution"]["reason"]
    assert result["evaluated"] and result["status"] == "rejected"
    validate_journal(result["portfolio_execution"]["trade_journal"])
    assert result["data"]["signal_quality"]["ic_consistent"]
    worker._record_prescreen_trial.assert_called_once()


@pytest.mark.parametrize("payload", [b"[]", b"{", b'{"result": 1}', None])
def test_report_api_preserves_snapshot_when_style_is_corrupt(tmp_path, monkeypatch, payload):
    from scripts import workspace_server as ws

    folder = tmp_path / "run"
    folder.mkdir()
    path = folder / "report_snapshot.json"
    snap = {"kind": "prescreen", "portfolio_execution": {"status": "COMPUTED"}, "metrics": {"rankic": 0.01}}
    if payload is None:
        snap["style_attribution"] = {"status": "computed", "dates": 999}
    raw = json.dumps(snap).encode()
    path.write_bytes(raw)
    if payload:
        path.with_name("style_attribution.json").write_bytes(payload)
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    monkeypatch.setitem(sys.modules, "certalpha.style_attribution", None)
    handler = object.__new__(ws.Handler)
    handler._json = Mock()
    handler.path = "/api/workspace/runs/run/report"
    handler.do_GET()
    response, = handler._json.call_args.args
    assert response["style_attribution"]["status"] == "unavailable"
    assert response["portfolio_execution"] == snap["portfolio_execution"]
    assert response["metrics"] == snap["metrics"]
    assert path.read_bytes() == raw


def test_backfill_can_retry_failed_inline_without_changing_original(tmp_path, monkeypatch):
    from scripts import backfill_style_attribution as script

    root = tmp_path / "workspace"
    folder = root / "abc"
    folder.mkdir(parents=True)
    (root / "history.jsonl").write_text('{"kind":"prescreen","runId":"abc"}')
    path = folder / "report_snapshot.json"
    journal = dict(sha256="abc", initial_date="2023-01-03", dates=["2023-01-04"])
    snap = dict(kind="prescreen", evaluated=True, style_attribution=evidence.unavailable("old"),
                portfolio_execution=dict(trade_journal=journal, protocol_hash="protocol"))
    raw = json.dumps(snap).encode()
    path.write_bytes(raw)
    target = folder / "style_attribution.json"
    target.write_bytes(b"[]")
    monkeypatch.setattr(sys, "argv", ["backfill", "abc"])
    monkeypatch.setattr(script, "RUNS_DIR", tmp_path)
    result = dict(status="partial", base_journal="abc", protocol="protocol",
                  dates=["2023-01-03", "2023-01-04"],
                  coverage=dict(eligible=12, matched=12, missing_industry=0, missing_size=0),
                  legs={k: dict(reason="no signal") for k in ("raw", "industry", "size", "joint")})
    monkeypatch.setattr(script, "replay", Mock(return_value=result))
    script.main()
    assert evidence.for_snapshot(path, raw, snap) == result
    saved = target.read_bytes()
    script.replay.return_value = evidence.unavailable("failure")
    script.main()
    assert target.read_bytes() == saved and path.read_bytes() == raw
    snap["portfolio_execution"]["protocol_hash"] = "mismatch"
    assert evidence.for_snapshot(path, raw, snap)["status"] == "unavailable"
