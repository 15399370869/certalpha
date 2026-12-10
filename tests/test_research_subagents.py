from unittest.mock import Mock, patch
import pytest

from certalpha.research_subagents import unpack, observe_stock
from scripts import workspace_server as ws

PARENT = "draft_123"
TASK = dict(stocks=["600519"], as_of="2021-06-29T16:00:00+08:00",
            signal_date="2021-06-29", horizon_sessions=5, strategies=["reversal_20"])


def stock(question=""):
    return unpack("stock-inquiry", dict(parentRef=PARENT, task=TASK, question=question))


def test_scoped_stock(monkeypatch):
    monkeypatch.delenv("CERTALPHA_AGENT_DATA_BUNDLE", raising=False)
    response = observe_stock(*stock("600519 是否高于均线？"))
    assert response["subagent"]["parentRef"] == PARENT
    assert response["result"]["parameters"]["strategies"] == ["trend_ma20"]
    assert response["result"]["status"] == "data_insufficient"
    assert response["result"]["trade_authority"] is False


@pytest.mark.parametrize("question", ["000858 是否反转？", "目标价是多少？", "公司董事长是谁？"])
def test_questions_outside_scope(question):
    with pytest.raises(ValueError):
        observe_stock(*stock(question))


@pytest.mark.parametrize("role,body", [
    ("stock-inquiry", {"parentRef":PARENT, "task":TASK, "kind":"confirm"}),
    ("factor-iteration", {"parentRef":PARENT, "factor":{"memory_mode":"branch", "action":"confirm"}}),
    ("factor-iteration", {"parentRef":"../escape", "factor":{"memory_mode":"branch"}}),
])
def test_child_rejects_wider_scope(role, body):
    with pytest.raises(ValueError):
        unpack(role, body)


def test_iteration_dispatch():
    handler = Mock()
    handler.path = "/api/workspace/subagents/factor-iteration"
    handler._csrf_check.return_value = True
    factor = {"memory_mode":"branch", "data_source":"csmar","universe":"hs300"}
    handler._body.return_value = {"parentRef": PARENT, "factor": factor}
    with patch.object(ws, "_llm_snapshot", return_value={"has_key":True,"api_key":"test","model":"mock"}), patch.object(ws, "freeze_llm_task", return_value={}):
        ws.Handler.do_POST(handler)
    args, kwargs = handler.runner.start.call_args
    assert args == ("ai_generate", factor)
    assert kwargs["subagent"]["role"] == "factor-iteration"
    assert kwargs["subagent"]["parentRef"] == PARENT
    handler._json.assert_called_once_with(handler.runner.start.return_value, 200)
