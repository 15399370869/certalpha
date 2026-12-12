"""Exercise the actual parent-selection receipt store with a local scripted decision."""
from types import SimpleNamespace
import json

import pytest

from certalpha import costeer_development, parent_selection, task_llm
from certalpha.branch_memory import iteration_references
from test_memory_exclusions import pair, write_history


@pytest.fixture
def selection(tmp_path, monkeypatch):
    history = tmp_path / "history.jsonl"
    candidates = [pair("first", 20), pair("second", 10)]
    for row, snapshot in candidates:
        for item in (row, snapshot):
            item["metrics"]["coverage"] = .9699
    write_history(history, candidates)
    preview = iteration_references(history, "csmar", "hs300")[2]
    body = dict(source="csmar", universe="hs300", version=preview["version"])
    task = dict(task_id="id", identity={"requested_model":"offline"})
    monkeypatch.setattr(task_llm, "client", lambda *a, **kw:SimpleNamespace(task=task))

    def select(hook=lambda:None):
        def worker(llm, params, source):
            hook()
            return dict(engine="test", version="test", wheelSha256="test",
                        decision=dict(selected_factor=[0], comparisons=["A","B"], rationale="选取",
                                      next_test="复核", falsifier="否证条件"))
        monkeypatch.setattr(costeer_development, "run_worker", worker)
        return parent_selection.choose(history, tmp_path, body, {"api_key":"test"})

    return history, candidates, select


def test_only_authorized_metrics_in_selection_note(selection):
    _, _, choose = selection
    r = choose()
    assert "RankIC" in r["verified_note"]
    assert "96.99%" not in r["verified_note"]


@pytest.mark.parametrize("target", ["selected", "other", "missing", "edit_receipt", "pointer"])
def test_selection_is_only_usable_for_the_original_candidates(selection, tmp_path, target):
    history, pairs, choose = selection
    r = choose()
    ident, version, selected = r["id"], r["reference_version"], r["selected_parent"]
    folder = tmp_path / "parent_selections"
    assert parent_selection.verify_receipt(tmp_path, ident, version, selected) == r
    if target == "pointer":
        wrong = "0" * 64
        (folder / ("latest-"+wrong+".txt")).write_text(ident, encoding="ascii")
        assert parent_selection.latest(tmp_path, wrong) is None
        return
    if target == "edit_receipt":
        path = folder / (ident+".json")
        receipt = json.loads(path.read_text(encoding="utf8"))
        receipt["comparisons"][0] = "changed"
        path.write_text(json.dumps(receipt), encoding="utf8")
    elif target == "missing":
        (tmp_path / selected / "report_snapshot.json").write_text("{}", encoding="utf8")
    else:
        for row, snap in pairs:
            if (row["runId"] == selected) == (target=="selected"):
                snap["demo"] = True
        write_history(history, pairs)
    assert parent_selection.latest(tmp_path, version) is None
    with pytest.raises(ValueError):
        parent_selection.verify_receipt(tmp_path, ident, version, selected)


def test_change_during_decision_is_not_published(selection, tmp_path):
    history, pairs, choose = selection
    def revoke():
        pairs[0][1]["demo"] = True
        write_history(history, pairs)
    with pytest.raises(ValueError):
        choose(revoke)
    assert not list((tmp_path / "parent_selections").glob("*"))
