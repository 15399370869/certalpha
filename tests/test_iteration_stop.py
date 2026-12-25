import json
import pytest

from certalpha.autoresearch_benchmark import run, verify
from certalpha.iteration_stop import stop_reason, replay_stops
from test_autoresearch_v2 import periods


@pytest.mark.parametrize("outcome,edit,n,reason", [
    ("failed", "", 3, "failed_streak"),
    ("insufficient", "window=4", 3, "insufficient_streak"),
    ("discard", "window=4", 4, "window_streak"),
    ("discard", "curve=tails", 5, "discard_streak"),
])
def test_first_stop_and_reset(outcome, edit, n, reason):
    rows = [dict(status=outcome, edit=edit)] * n
    assert stop_reason(rows[:-1], 10, True) is None
    assert stop_reason(rows, 10, True) == reason
    assert stop_reason([*rows[:-1], dict(status="keep"), rows[-1]], 10, True) is None
    assert stop_reason(rows, 10, False) is None
    assert stop_reason(rows, n, True) == "budget_exhausted"


def test_failed_branch_closes_before_next_model_request(tmp_path, periods):
    dev, audit = periods
    class Invalid:
        calls = 0
        def chat(self, *args):
            self.calls += 1
            return "{}"
    model = Invalid()
    def load():
        assert model.calls == 3
        assert json.loads((tmp_path/"events.jsonl").read_bytes().splitlines()[-1])["kind"] == "FREEZE"
        return audit
    s = run(tmp_path, dev, load, binding={}, budget=9, model=model)
    r, = s["rows"]
    assert r["stop"] == "failed_streak" and r["spent"] == r["failed"] == 3
    assert r["candidate_id"].endswith("/0")
    assert verify(tmp_path)["attempts"] == 3
    events = list(map(json.loads,(tmp_path/"events.jsonl").read_bytes().splitlines()))
    selection = next(e["payload"] for e in events if e["kind"] == "SELECTION")
    selection["stop"] = "window_streak"
    with pytest.raises(ValueError,match="selection"):
        replay_stops(events,s["protocol"],s["rows"])


def test_one_branch_stopping_does_not_close_siblings(tmp_path, periods, monkeypatch):
    from certalpha.factor_repair import Formula
    dev, audit = periods
    original = dev.evaluate
    def evaluate(formula):
        if formula.family == "trend" and formula != Formula("trend"):
            raise RuntimeError("isolated failure")
        return original(formula)
    monkeypatch.setattr(dev, "evaluate", evaluate)
    s = run(tmp_path, dev, lambda:audit, binding={}, budget=9, families=("trend","reversal"))
    trend, reversal = s["rows"]
    assert trend["stop"] == "failed_streak" and trend["spent"] == 3
    assert reversal["spent"] > trend["spent"]
    assert verify(tmp_path)["attempts"] == 3 + reversal["spent"]
    events = list(map(json.loads,(tmp_path/"events.jsonl").read_bytes().splitlines()))
    closed = next(i for i,e in enumerate(events)
                  if e["kind"] == "SELECTION" and e["payload"]["task"] == trend["task"])
    assert any(e["kind"] == "ATTEMPT" for e in events[closed+1:])
    assert not any(e["kind"] == "ATTEMPT" and e["payload"]["candidate_id"].startswith("trend-")
                   for e in events[closed+1:])


def test_fixed_benchmark_keeps_all_rounds(tmp_path, periods):
    dev, audit = periods
    class Bad:
        def chat(self,*args):
            return "{}"
    s = run(tmp_path, dev, lambda:audit, binding={}, budget=4, model=Bad(),
            families=("trend","volume"), benchmark=True)
    assert "stop_policy" not in s["protocol"]
    assert all(row["spent"]==4 for row in s["rows"])
    assert verify(tmp_path)["attempts"] == 48
