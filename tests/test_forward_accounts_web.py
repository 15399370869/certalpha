import json
import sqlite3

from certalpha import factor_forward_accounts as accounts
from certalpha.forward_accounts_web import request
from test_factor_forward_accounts import at, bundle, campaign


def active_pointer(tmp_path, campaign):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "runtime_manifest.json").write_text("{}")
    contract = json.loads((campaign / "contract.json").read_text(encoding="utf-8"))
    active = tmp_path / "active.json"
    active.write_text(json.dumps({
        "runtime": "runtime", "campaign": campaign.name,
        "contract_sha256": contract["sha256"],
    }))
    return active


def test_missing_and_waiting_accounts(tmp_path, campaign):
    assert request(tmp_path / "missing.json")[0]["status"] == "not_mounted"
    active = active_pointer(tmp_path, campaign)
    overview, code = request(active)
    assert code == 200
    assert overview["account_count"] == 2
    assert all(row["metrics"] is None for row in overview["accounts"])
    assert all(row["valid_signals"] == 0 for row in overview["accounts"])
    assert request(active, "unknown")[1] == 404


def test_blocked_data_keeps_prior_settlement(tmp_path, campaign, monkeypatch):
    active = active_pointer(tmp_path, campaign)
    at(monkeypatch, "2022-01-04")
    accounts.capture(campaign, bundle(tmp_path, "2022-01-04"))
    at(monkeypatch, "2022-01-05")
    accounts.capture(campaign, bundle(tmp_path, "2022-01-05", 271))
    assert accounts.settle(campaign)["status"] == "SETTLED"

    attempt = campaign / "after_close_service"
    attempt.mkdir()
    (attempt / "latest.json").write_text(json.dumps({
        "day": "2022-01-06", "status": "PARTIAL_OR_BLOCKED",
        "reason": "MISSING_INPUT",
    }))
    overview, code = request(active)
    assert code == 200
    assert overview["status"] == "data_blocked"
    assert all(row["metrics"]["end"] == "2022-01-05" for row in overview["accounts"])
    detail, code = request(active, "public")
    assert code == 200
    assert detail["detail"]["journal"]["trade_count"] > 0
    assert detail["detail"]["metrics"]["sharpe"] is None


def test_tampered_settlement_is_rejected(tmp_path, campaign, monkeypatch):
    active = active_pointer(tmp_path, campaign)
    at(monkeypatch, "2022-01-04")
    accounts.capture(campaign, bundle(tmp_path, "2022-01-04"))
    at(monkeypatch, "2022-01-05")
    accounts.capture(campaign, bundle(tmp_path, "2022-01-05", 271))
    assert accounts.settle(campaign)["status"] == "SETTLED"
    with sqlite3.connect(campaign / "accounts.sqlite3") as db:
        db.execute("DROP TRIGGER no_update_settlements")
        row = db.execute("SELECT body FROM settlements WHERE account='public'").fetchone()
        body = json.loads(row[0])
        body["summary"]["net_return"] = 123
        db.execute("UPDATE settlements SET body=? WHERE account='public'", (json.dumps(body),))
    result, code = request(active)
    assert code == 503
    assert result["status"] == "invalid_artifacts"
