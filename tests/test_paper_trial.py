"""Independent chat trial: exercise only local fixtures, never a production run."""
import json
from unittest.mock import Mock

import pytest

from certalpha.chat_prescreen_plan import prescreen_plan
from certalpha.chat_workflow import ChatWorkflow
from certalpha.research_chat import ChatSession
from certalpha.mine_receipt import MineFactorReceipt

TRIAL = "独立历史试算"
EXEC = "继续当前已批准计划中的未完成步骤，不重复任何已尝试步骤。"
FORM = dict(name="已锁定的市场假设", hypothesis="成交量较高的股票未来五日收益较高",
            expression="rank(volume)", family="price_volume", universe="hs300",
            start_date="2017-01-01", end_date="2022-12-31", direction=1,
            signal_update_days=1, rebalance_days=5, top_n=30, smoothing_window=1)


@pytest.fixture
def approved(tmp_path, monkeypatch):
    wf = ChatWorkflow(tmp_path / "chat_workflows", "offline", strategies_dir=tmp_path / "strategies")
    wf.propose(prescreen_plan(FORM))
    wf.human_action("approve", wf.state["plan_hash"], wf.state["version"])
    cs = ChatSession(Mock(), bridge=Mock(), notes_dir=str(tmp_path / "shared"), workflow=wf, verbose=False)
    cs.tools.paper_context_required = True
    cs.history = [dict(role="user", content="找一篇论文，给出经济假设和因子表达式")]
    cs.tools.sources = [dict(n=1, id="id", source_type="paper", title="Test",
                             url="https://example.org/article", pdf_verified=True, last_read=True,
                             pdf_sha256="a"*64, pdf_text_chars=2121, paper_id="pdf:"+"a"*64)]
    monkeypatch.setattr("certalpha.chat_research_state.restore_sources", lambda rows, notes_dir: rows)
    cs.tools.mine_factor = Mock(return_value=MineFactorReceipt.incomplete(
        "[挖掘未执行] 论文数据检查未通过: 缺少本地核验的论文—标的—数据绑定"))
    cs.client.chat = Mock(side_effect=AssertionError("must not spend a model call"))
    cs.previews = []
    cs.on_draft = cs.previews.append
    return cs


def test_approved_paper_dispatch_uses_exact_parameters_and_cannot_retry(approved):
    out = approved.send(EXEC)
    assert "独立历史试算" in out and "数据绑定" in out
    assert not approved.client.chat.called
    call = approved.tools.mine_factor.call_args
    assert call.args == (FORM["expression"],)
    assert call.kwargs["direction"] == 1 and call.kwargs["data_source"] == "csmar"
    assert call.kwargs["universe"] == "hs300" and call.kwargs["start_date"] == FORM["start_date"]
    assert approved.workflow.state["steps"][0]["status"] == "failed"
    assert "未重复" in approved.send(EXEC) and approved.tools.mine_factor.call_count == 1


@pytest.mark.parametrize("bad", ["step", "hash", "stage", "approval", "source", "version", "cancel"])
def test_missing_or_modified_authority_is_never_sufficient(approved, bad, monkeypatch):
    from certalpha import paper_trial
    launch = Mock(side_effect=AssertionError("unapproved launch"))
    monkeypatch.setattr(paper_trial, "_launch", launch)
    s = approved.workflow.state
    if bad == "hash":
        s["plan"]["goal"] = "changed"
    if bad == "step":
        s["steps"][0]["command"]["expression"] = "rank(open)"
    if bad == "version":
        s["version"] += 1
    if bad == "approval":
        s["approval"] = None
    if bad == "stage":
        s["stage"] = "plan"
    if bad == "source":
        approved.tools.sources[0]["pdf_verified"] = False
    if bad == "cancel":
        approved.cancel_check = lambda: True
    assert approved.send(TRIAL)
    assert not launch.called and not approved.tools.mine_factor.called


def test_trial_keeps_approval_and_evidence_and_replays_receipt(approved, monkeypatch):
    from certalpha import paper_trial
    original = approved.workflow.snapshot()
    launches = []
    def launch(request, dest, session):
        launches.append(request)
        assert request["command"] == original["steps"][0]["command"]
        assert request["sources"][0]["paper_id"] == "pdf:" + "a"*64
        assert request["plan_hash"] == original["plan_hash"]
        assert request["scope"] == "independent_history"
        return dict(status="not_evaluated", reason="测试无行情，禁止使用模拟数据")
    monkeypatch.setattr(paper_trial, "_launch", launch)
    first = approved.send(TRIAL)
    assert "测试无行情" in first and "扣费后累计" not in first
    again = approved.send(TRIAL)
    assert "测试无行情" in again and len(launches) == 1
    assert approved.workflow.snapshot() == original and not approved.tools.mine_factor.called
    assert not (approved.workflow.root.parent.parent / "history.jsonl").exists()
    assert not approved.client.chat.called


def test_independent_trial_never_upgrades_formal_rejection(approved, monkeypatch):
    from certalpha import paper_trial
    approved.send(EXEC)
    s = approved.workflow.snapshot()
    assert s["steps"][0]["execution_receipt"]["execution_status"] == "not_executed"
    launch = Mock(return_value=dict(status="not_evaluated", reason="数据无效"))
    monkeypatch.setattr(paper_trial, "_launch", launch)
    assert "数据无效" in approved.send(TRIAL)
    assert launch.call_count == 1
    assert approved.workflow.snapshot() == s and approved.tools.mine_factor.call_count == 1


def test_trial_cached_receipt_rechecks_journal_and_request(approved, monkeypatch):
    from certalpha import paper_trial
    from certalpha.chat_workflow import file_hash
    def produce(request, where, session):
        path = where / "journal.json.gz"
        path.write_bytes(b"test")
        return dict(status="computed", journal_sha256=file_hash(path))
    launch = Mock(side_effect=produce)
    monkeypatch.setattr(paper_trial, "_launch", launch)
    monkeypatch.setattr(paper_trial, "render", lambda req, response: "OK")
    assert approved.send(TRIAL) == "OK"
    assert "没有重复" in approved.send(TRIAL)
    directory = launch.call_args.args[1]
    (directory / "journal.json.gz").write_bytes(b"tampered")
    assert "指纹" in approved.send(TRIAL)
    assert launch.call_count == 1


def test_view_is_read_only_even_when_no_receipt_exists(approved, monkeypatch):
    from certalpha import paper_trial
    launch = Mock(side_effect=AssertionError("view cannot start a run"))
    monkeypatch.setattr(paper_trial, "_launch", launch)
    folder = paper_trial._directory(approved, approved.workflow.state)
    assert "没有" in approved.send("查看独立历史试算")
    assert not folder.exists() and not launch.called
    assert not approved.client.chat.called and not approved.tools.mine_factor.called


def test_web_report_is_immutable_and_a_write_error_does_not_discard_success(approved, monkeypatch):
    from certalpha import paper_trial
    import hashlib

    def simulate(request, folder, chat):
        path = folder / "journal.json.gz"
        path.write_bytes(b"example")
        return dict(status="computed", journal_sha256=paper_trial.file_hash(path))

    launch = Mock(side_effect=simulate)
    monkeypatch.setattr(paper_trial, "_launch", launch)
    monkeypatch.setattr(paper_trial, "render", lambda req, res: "## 独立试算\n\n网页结果")
    first = approved.send(TRIAL)
    root = launch.call_args.args[1]
    digest = hashlib.sha256(first.encode("utf8")).hexdigest()
    md = root / f"report-{digest[:12]}.md"
    assert md.read_bytes() == first.encode("utf8")
    assert "没有重复" in approved.send(TRIAL)
    assert list(root.glob("report-*.md")) == [md]
    md.write_bytes(b"edited outside")
    note = approved.send(TRIAL)
    assert "网页结果" in note and "未保存" in note and md.read_bytes() == b"edited outside"
    assert launch.call_count == 1


def test_ordinary_conversation_and_pit_do_not_authorize_trial(approved, monkeypatch):
    from certalpha import paper_trial
    launch = Mock(side_effect=AssertionError("unexpected trial"))
    monkeypatch.setattr(paper_trial, "_launch", launch)
    assert paper_trial.route(approved, "请解释独立历史试算", None) is None
    assert "不适用" in paper_trial.route(approved, TRIAL, [{"text": "附件"}])
    approved._pit_as_of = "2018-01-02"
    assert "不适用" in paper_trial.route(approved, TRIAL, None)
    assert not launch.called


def test_subprocess_rejects_non_authorized_request_before_loading_data(approved, tmp_path):
    from certalpha import paper_trial
    from certalpha.chat_workflow import digest
    s = approved.workflow.snapshot()
    request = dict(command=s["steps"][0]["command"], plan=s["plan"], approval=s["approval"],
                   scope="invalid-offline-test", task_id=s["task_id"])
    # A malformed envelope is refused by the actual isolated executable without data access.
    paper_trial._write(tmp_path / "request.json", dict(request=request, request_sha256=digest(request)))
    record = paper_trial._launch(request, tmp_path, approved)
    assert record["status"] == "not_evaluated" and "冻结" in record["reason"]
    assert not (tmp_path / "data.ok").exists()


def test_explicit_retry_retains_failed_receipt_without_repeating_success(approved, monkeypatch):
    from certalpha import paper_trial
    retry = "重试独立历史试算"
    monkeypatch.setattr(paper_trial, "render", lambda req, result: result["status"])
    def run(request, where, chat):
        if where.name == "v1":
            return dict(status="not_evaluated", reason="diagnostic")
        assert where.name == "r2"
        path = where / "journal.json.gz"
        path.write_bytes(b"test")
        return dict(status="computed", journal_sha256=paper_trial.file_hash(path))
    launch = Mock(side_effect=run)
    monkeypatch.setattr(paper_trial, "_launch", launch)
    assert "没有可重试" in approved.send(retry)
    assert "not_evaluated" in approved.send(TRIAL)
    first = launch.call_args.args[1] / "result.json"
    previous = first.read_bytes()
    assert "not_evaluated" in approved.send("查看独立历史试算")
    assert "没有重复" in approved.send(TRIAL)
    assert "computed" in approved.send(retry)
    assert "没有重复" in approved.send(retry)
    assert "computed" in approved.send(TRIAL)
    assert "未另行" in approved.send(EXEC) and not approved.tools.mine_factor.called
    assert launch.call_count == 2 and first.read_bytes() == previous
