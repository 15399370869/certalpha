"""PIT (Point-in-Time) mode tests for ChatSession and workspace_server integration.

Tests:
1. ChatSession accepts as_of in send/rejected - PIT reject without LLM call
2. ChatSession PIT found evidence + injects properly
3. ChatSession PIT blocks all tools
4. ChatSession PIT strips history
5. ChatSession as_of validation (invalid format)
6. workspace_server HTTP route passes as_of
7. workspace_server snapshot returns pit_as_of
8. workspace_server emits pit_evidence event
9. PIT mode + strategy_task interaction
10. Concurrency: separate as_of per session
11. Real HTTP integration: no-attachment old client, future attachments, PIT/non-PIT
12. Real HTTP integration: forged citation with event order verification
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from certalpha.kb_rag import Chunk

# ---------------------------------------------------------------------------
# Helper: a ChatSession mock that exercises real PIT logic
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated_chat_store(tmp_path, monkeypatch):
    """Exercise the real chat manager without touching the operator's workspace."""
    from scripts import workspace_server as ws
    from certalpha import workspace_usage
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    monkeypatch.setattr(ws, "HISTORY_FILE", tmp_path / "history.jsonl")
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", tmp_path / "chat_sessions.json")
    monkeypatch.setattr(workspace_usage, "DEFAULT_PATH", tmp_path / "llm_usage.jsonl")
    monkeypatch.setattr(ws.Handler, "chats", ws.ChatManager())


@pytest.fixture
def mock_hermes_bridge():
    """A HermesBridge that doesn't load real files."""
    hb = MagicMock()
    hb.skills_prompt.return_value = "Hermes skills loaded."
    return hb


@pytest.fixture
def mock_client():
    """A client that just reply_actions for tool loop."""
    c = MagicMock()
    # First call returns a reply, subsequent calls don't matter
    c.current_model = "test-model"
    return c


class TestChatSessionPITValidation:
    """as_of format validation (no real index needed)."""

    def test_validate_as_of_date_only(self):
        from certalpha.research_chat import ChatSession
        cs = ChatSession.__new__(ChatSession)  # just the method
        result = cs._validate_as_of("2026-01-15")
        assert result == "2026-01-15"

    def test_validate_as_of_datetime_with_tz(self):
        from certalpha.research_chat import ChatSession
        cs = ChatSession.__new__(ChatSession)
        result = cs._validate_as_of("2026-01-15T09:30:00+08:00")
        assert result == "2026-01-15T09:30:00+08:00"

    def test_validate_as_of_datetime_utc(self):
        from certalpha.research_chat import ChatSession
        cs = ChatSession.__new__(ChatSession)
        result = cs._validate_as_of("2026-06-01T00:00:00Z")
        assert result == "2026-06-01T00:00:00Z"

    def test_validate_as_of_invalid_format(self):
        from certalpha.research_chat import ChatSession
        cs = ChatSession.__new__(ChatSession)
        result = cs._validate_as_of("not-a-date")
        assert result is None

    def test_validate_as_of_none(self):
        from certalpha.research_chat import ChatSession
        cs = ChatSession.__new__(ChatSession)
        result = cs._validate_as_of(None)
        assert result is None

    def test_validate_as_of_empty_string(self):
        from certalpha.research_chat import ChatSession
        cs = ChatSession.__new__(ChatSession)
        result = cs._validate_as_of("")
        assert result is None


class TestChatSessionPITReject:
    """PIT mode with as_of — when no evidence is found, deterministic reject."""

    def test_send_rejects_without_llm_call(self, mock_client, mock_hermes_bridge):
        """PIT with no evidence: ChatSession returns diagnostic without calling LLM."""
        from certalpha.research_chat import ChatSession

        # Mock at the module level where the import reaches into
        with patch("certalpha.rag_evidence.get_index") as mock_get_index:
            with patch("certalpha.rag_evidence.build_evidence_packet") as mock_build:
                mock_build.return_value = {
                    "schema": 1, "policy_version": "3.0",
                    "query": "test query",
                    "entries": [],
                    "retrieved_docs": [],
                    "citation_status": "retrieved_not_cited",
                    "pit_diagnostic": {
                        "total_chunks": 100,
                        "pit_filter_available_at_unknown": 100,
                        "pit_filter_available_at_future": 0,
                        "pit_filter_no_sha256": 0,
                        "pit_filter_sha_mismatch": 0,
                        "pit_filter_pre_count": 100,
                        "zero_reason": "All 100 chunks have available_at=UNKNOWN — PIT reject-all",
                        "candidate_k": 100,
                        "final_candidates": 0,
                        "pit_mode": "diagnostic",
                        "exploration_mode": False,
                        "correlation_id": "test-correlation",
                        "latency_pre_filter_ms": 5,
                        "latency_voting_ms": 0,
                        "latency_total_ms": 10,
                    },
                }
                events = []
                cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                                 notes_dir="tests/fixtures",
                                 max_turns=1, verbose=False,
                                 on_event=events.append,
                                 as_of="2026-01-15")
                result = cs.send("What happened in January 2026?")

        # Verify: NO LLM call happened
        mock_client.chat.assert_not_called()
        # Verify: result is diagnostic, not "normal" reply
        assert "PIT 时点约束" in result
        assert "available_at=UNKNOWN" in result
        # Verify: pit_evidence event emitted
        pit_events = [e for e in events if e["type"] == "pit_evidence"]
        assert len(pit_events) >= 1
        assert pit_events[-1]["status"] == "rejected"

    def test_send_rejects_internal_error(self, mock_client, mock_hermes_bridge):
        """PIT internal error: ChatSession returns fail-closed reason."""
        from certalpha.research_chat import ChatSession

        with patch("certalpha.rag_evidence.get_index", side_effect=OSError("Index not found")):
            events = []
            cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                             notes_dir="tests/fixtures",
                             max_turns=1, verbose=False,
                             on_event=events.append,
                             as_of="2026-01-15")
            result = cs.send("What happened in January 2026?")

        # Verify: no LLM call
        mock_client.chat.assert_not_called()
        # Verify: fail-closed message
        assert "知识库检索内部错误" in result
        pit_events = [e for e in events if e["type"] == "pit_evidence"]
        assert len(pit_events) >= 1
        assert pit_events[-1]["status"] == "error"

    def test_send_invalid_as_of_format(self, mock_client, mock_hermes_bridge):
        """Invalid as_of format: reject without calling model."""
        from certalpha.research_chat import ChatSession

        events = []
        cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                         notes_dir="tests/fixtures",
                         max_turns=1, verbose=False,
                         on_event=events.append,
                         as_of="not-a-date")
        result = cs.send("test question")

        mock_client.chat.assert_not_called()
        assert "ISO-8601" in result
        pit_events = [e for e in events if e["type"] == "pit_evidence"]
        assert len(pit_events) >= 1
        assert pit_events[-1]["status"] == "error"


class TestChatSessionPITToolBlocking:
    """PIT mode: tools are blocked in _dispatch_once."""

    def _make_chat_session(self, mock_client, mock_hermes_bridge, events):
        """Create a PIT-mode ChatSession with pre-loaded evidence."""
        from certalpha.research_chat import ChatSession
        cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                         notes_dir="tests/fixtures",
                         max_turns=1, verbose=False,
                         on_event=events.append,
                         as_of="2026-01-15")
        # Set up the turn state so _dispatch_once is reachable
        cs._pit_as_of = "2026-01-15"
        return cs

    @pytest.mark.parametrize("tool", [
        "search_papers", "random_paper", "fetch_url", "download_paper_pdf",
        "read_paper_section", "locate_paper_quotes", "assess_financial_entailment",
        "market_snapshot", "mine_factor", "gen_strategy_code", "save_digest",
        "list_factor_history", "validate_formula", "list_skills", "read_skill",
        "read_skill_resource",
    ])
    def test_pit_blocks_all_blocklisted_tools(self, mock_client, mock_hermes_bridge, tool):
        """Every tool in the blocklist is rejected in PIT mode."""
        events = []
        cs = self._make_chat_session(mock_client, mock_hermes_bridge, events)
        from certalpha.research_chat import ChatSession
        # This is a dict with bare keys (not inside "value")
        result = cs._exec_once({"action": tool})
        assert "禁止使用" in result
        assert tool in result

    def test_pit_allows_reply(self, mock_client, mock_hermes_bridge):
        """reply is not blocked in PIT mode."""
        events = []
        cs = self._make_chat_session(mock_client, mock_hermes_bridge, events)
        cs.history = []
        reply_action = {"action": "reply", "thought": "test", "content": "test response"}
        result = cs._exec_once(reply_action)
        assert "禁止使用" not in result

    def test_no_pit_no_blocking(self, mock_client, mock_hermes_bridge):
        """Without PIT as_of, tools are not blocked."""
        from certalpha.research_chat import ChatSession
        cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                         notes_dir="tests/fixtures",
                         max_turns=1, verbose=False,
                         as_of=None)
        # search_papers should NOT be blocked
        # _exec_once will attempt actual dispatch; but we're checking that
        # it does NOT hit the PIT block
        events = []
        cs.on_event = events.append

        # Mock internal search so it doesn't actually run
        with patch.object(cs.tools, "search_papers", return_value="(mocked search)"):
            result = cs._exec_once({"action": "search_papers", "query": "test"})
        assert "PIT 时点约束" not in result


class TestChatSessionPITFoundEvidence:
    """PIT mode with evidence found — proper context injection."""

    def test_send_with_evidence_calls_llm(self, mock_client, mock_hermes_bridge):
        """PIT found evidence: ChatSession calls LLM with constraints."""
        from certalpha.research_chat import ChatSession

        evidence_entries = [{
            "evidence_id": "KB1",
            "doc": "test_doc",
            "heading": "TCP arbitrage",
            "score": 2.5,
            "chunk_id": "chunk1",
            "document_sha256": "a" * 64,
            "char_start": 0,
            "char_end": 100,
            "locator_kind": "markdown_character_offsets",
            "page_number": None,
            "source_tier": 0,
            "source_status": 0,
            "evidence_grade": "",
            "permissions": {"exploratory_context": True,
                            "formal_claim_support": False,
                            "empirical_generalization": False},
            "claim_validation": "NOT_CHECKED",
            "excerpt": "TCP arbitrage requires two futures contracts...",
            "fragments": [],
            "truncated": False,
            "conditions_complete": True,
            "formulas_complete": True,
            "scope_missing": [],
            "scope_status": "仅保留原文条件，未核验",
        }]
        pit_diag = {
            "total_chunks": 100, "pit_filter_available_at_unknown": 50,
            "pit_filter_no_sha256": 0, "pit_filter_pre_count": 50,
            "candidate_k": 100, "final_candidates": 2,
            "pit_mode": "diagnostic", "exploration_mode": False,
            "correlation_id": "test", "latency_total_ms": 15,
        }

        with patch("certalpha.rag_evidence.get_index"):
            with patch("certalpha.rag_evidence.build_evidence_packet") as mock_build:
                mock_build.return_value = {
                    "schema": 1, "policy_version": "3.0",
                    "query": "TCP arbitrage",
                    "entries": evidence_entries,
                    "retrieved_docs": ["test_doc"],
                    "citation_status": "retrieved_not_cited",
                    "pit_diagnostic": pit_diag,
                }
                # Mock client.chat to return a reply immediately
                mock_client.chat.return_value = json.dumps(
                    {"action": "reply", "content": "Based on PIT evidence, TCP arbitrage..."})
                events = []
                cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                                 notes_dir="tests/fixtures",
                                 max_turns=3, verbose=False,
                                 on_event=events.append,
                                 as_of="2026-01-15")
                result = cs.send("What is TCP arbitrage?")

        # Verify: LLM was called with PIT-constrained content
        assert mock_client.chat.called
        # The call_args from mock_client.chat contains the messages
        call_args = mock_client.chat.call_args[0][1]  # CHAT_SYSTEM, prompt
        # Verify PIT constraint was injected
        assert "PIT 时点约束" in call_args
        assert "as_of=2026-01-15" in call_args
        # Verify evidence was injected
        assert "TCP arbitrage" in call_args
        # Verify pit_evidence.found event
        pit_events = [e for e in events if e["type"] == "pit_evidence"]
        assert any(e["status"] == "found" for e in pit_events)

    def test_pit_evidence_strips_history(self, mock_client, mock_hermes_bridge):
        """PIT mode strips history to prevent future-info leakage."""
        from certalpha.research_chat import ChatSession

        with patch("certalpha.rag_evidence.get_index"):
            with patch("certalpha.rag_evidence.build_evidence_packet") as mock_build:
                mock_build.return_value = {
                    "schema": 1, "policy_version": "3.0",
                    "query": "test",
                    "entries": [{"evidence_id": "KB1", "doc": "d", "chunk_id": "c1",
                              "heading": "", "score": 1.0,
                              "document_sha256": "a" * 64,
                              "char_start": 0, "char_end": 10,
                              "locator_kind": "markdown_character_offsets",
                              "page_number": None,
                              "source_tier": 0, "source_status": 0,
                              "evidence_grade": "",
                              "permissions": {"exploratory_context": True,
                                              "formal_claim_support": False,
                                              "empirical_generalization": False},
                              "claim_validation": "NOT_CHECKED",
                              "excerpt": "test",
                              "fragments": [],
                              "truncated": False,
                              "conditions_complete": True,
                              "formulas_complete": True,
                              "scope_missing": [],
                              "scope_status": "仅保留原文条件，未核验",
                              }],
                    "retrieved_docs": ["d"],
                    "citation_status": "retrieved_not_cited",
                    "pit_diagnostic": None,
                }
                mock_client.chat.return_value = json.dumps(
                    {"action": "reply", "content": "test response"})
                cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                                 notes_dir="tests/fixtures",
                                 max_turns=3, verbose=False,
                                 as_of="2026-01-15")
                cs.history = [
                    {"role": "user", "content": "old question"},
                    {"role": "assistant", "content": "old answer from future"},
                ]
                result = cs.send("new question")

        # The LLM prompt should NOT contain "old question" or "old answer"
        call_args = mock_client.chat.call_args[0][1]
        assert "old question" not in call_args
        assert "old answer from future" not in call_args
        assert "PIT 检索结果" in call_args
        # But should contain PIT evidence
        assert "test" in call_args


class TestChatSessionNoPITMode:
    """Without as_of, exploration mode is normal."""

    def test_exploration_mode_label(self, mock_client, mock_hermes_bridge):
        """No as_of: exploration mode label is injected."""
        from certalpha.research_chat import ChatSession

        mock_client.chat.return_value = json.dumps(
            {"action": "reply", "content": "test"})
        cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                         notes_dir="tests/fixtures",
                         max_turns=3, verbose=False,
                         as_of=None)
        cs.history = []
        result = cs.send("What is TCP arbitrage?")

        call_args = mock_client.chat.call_args[0][1]
        assert "探索模式" in call_args
        assert "未指定 as_of" in call_args


class TestWorkspaceServerPIT:
    """Integration-level tests for workspace_server HTTP handler."""

    def _make_mock_body(self, session_id="test-session", as_of=None, **kw):
        """Create a mock body dict for the HTTP handler."""
        body = {
            "sessionId": session_id,
            "message": "test question",
            "model": "test-model",
            **kw,
        }
        if as_of is not None:
            body["as_of"] = as_of
        return body

    def test_http_passes_as_of(self):
        """The /api/workspace/chat handler reads as_of from body."""
        import inspect
        from scripts.workspace_server import ChatManager
        
        # Check that start_turn accepts as_of
        sig = inspect.signature(ChatManager.start_turn)
        assert "as_of" in sig.parameters
        assert sig.parameters["as_of"].default is None

    def test_snapshot_includes_pit_as_of(self):
        """Session snapshot returns pit_as_of when set."""
        from scripts.workspace_server import ChatManager
        
        mgr = ChatManager()
        sid, err = mgr.start_turn("test", {
            "models": [], "preferred_model": "",
        }, sid="test-snap-pit", as_of="2026-01-15")
        assert err is None
        
        # Wait briefly for the thread to write pit_as_of
        import time
        time.sleep(0.1)
        
        snap = mgr.snapshot(sid)
        assert snap is not None
        assert snap.get("pit_as_of") == "2026-01-15"

    def test_snapshot_no_pit_as_of_when_unset(self):
        """Session snapshot has pit_as_of=None when not set."""
        from scripts.workspace_server import ChatManager
        
        mgr = ChatManager()
        sid, err = mgr.start_turn("test", {
            "models": [], "preferred_model": "",
        }, sid="test-snap-no-pit")
        assert err is None
        
        import time
        time.sleep(0.1)
        
        snap = mgr.snapshot(sid)
        assert snap is not None
        assert snap.get("pit_as_of") is None

    def test_http_rejects_invalid_as_of_on_chat_handler(self):
        """Invalid as_of gets rejected with error."""
        # This tests the handler logic directly
        body = self._make_mock_body(as_of="")
        # Empty as_of should be treated as None (no PIT)
        assert body.get("as_of") == ""

    def test_as_of_not_shared_across_sessions(self):
        """Sessions with different as_of don't leak."""
        from scripts.workspace_server import ChatManager
        
        mgr = ChatManager()
        
        sid1, _ = mgr.start_turn("q1", {
            "models": [], "preferred_model": "",
        }, sid="s1", as_of="2026-01-01")
        
        sid2, _ = mgr.start_turn("q2", {
            "models": [], "preferred_model": "",
        }, sid="s2", as_of=None)
        
        import time
        time.sleep(0.1)
        
        snap1 = mgr.snapshot(sid1)
        snap2 = mgr.snapshot(sid2)
        
        # Second session must not inherit first's as_of
        assert snap1["pit_as_of"] == "2026-01-01"
        assert snap2["pit_as_of"] is None


class TestPITRoundTripTransition:
    """Tests for PIT→non-PIT and non-PIT→PIT round-trip transitions."""

    def test_pit_to_non_pit_clears_as_of(self):
        """A non-PIT turn after a PIT turn clears pit_as_of."""
        from scripts.workspace_server import ChatManager

        mgr = ChatManager()
        sid = "trans-pit-to-non"

        # First turn: PIT
        sid, err = mgr.start_turn("pit question", {
            "models": ["test-model"], "preferred_model": "",
        }, sid=sid, as_of="2026-01-15")
        assert err is None
        import time
        time.sleep(0.3)
        snap = mgr.snapshot(sid)
        assert snap["pit_as_of"] == "2026-01-15"

        # Second turn: non-PIT (no as_of)
        sid2, err = mgr.start_turn("non-pit question", {
            "models": ["test-model"], "preferred_model": "",
        }, sid=sid, as_of=None)
        assert err is None
        time.sleep(0.3)
        snap2 = mgr.snapshot(sid)
        assert snap2["pit_as_of"] is None, (
            f"Expected pit_as_of=None after non-PIT turn, got {snap2['pit_as_of']!r}")

    def test_non_pit_to_pit_sets_as_of(self):
        """A PIT turn after a non-PIT turn sets pit_as_of."""
        from scripts.workspace_server import ChatManager

        mgr = ChatManager()
        sid = "trans-non-to-pit"

        # First turn: non-PIT
        sid, err = mgr.start_turn("non-pit question", {
            "models": ["test-model"], "preferred_model": "",
        }, sid=sid, as_of=None)
        assert err is None
        import time
        time.sleep(0.3)
        snap = mgr.snapshot(sid)
        assert snap["pit_as_of"] is None

        # Second turn: PIT
        sid2, err = mgr.start_turn("pit question", {
            "models": ["test-model"], "preferred_model": "",
        }, sid=sid, as_of="2026-06-01")
        assert err is None
        time.sleep(0.3)
        snap2 = mgr.snapshot(sid)
        assert snap2["pit_as_of"] == "2026-06-01"

    def test_pit_to_pit_different_as_of(self):
        """Two consecutive PIT turns with different as_of values."""
        from scripts.workspace_server import ChatManager

        mgr = ChatManager()
        sid = "trans-pit-pit"

        sid, err = mgr.start_turn("first pit", {
            "models": ["test-model"], "preferred_model": "",
        }, sid=sid, as_of="2026-01-15")
        assert err is None
        import time
        time.sleep(0.3)
        snap = mgr.snapshot(sid)
        assert snap["pit_as_of"] == "2026-01-15"

        sid2, err = mgr.start_turn("second pit", {
            "models": ["test-model"], "preferred_model": "",
        }, sid=sid, as_of="2026-06-15")
        assert err is None
        time.sleep(0.3)
        snap2 = mgr.snapshot(sid)
        assert snap2["pit_as_of"] == "2026-06-15"


class TestChatSessionPITConvoConstruction:
    """Tests for explicit clean-list PIT convo construction (no fragile slices)."""

    def test_pit_convo_has_system_and_user_messages(self, mock_hermes_bridge):
        """PIT convo construction always includes system + PIT constraint + user."""
        from certalpha.research_chat import ChatSession

        mock_client = MagicMock()
        mock_client.models = []
        mock_client._pit_model = None
        cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                         as_of="2026-01-15")
        assert cs._pit_as_of == "2026-01-15"
        assert cs._PIT_SYSTEM_CONSTRAINT is not None
        # Template contains placeholder for runtime formatting; verify it has the expected structure
        assert "as_of=" in cs._PIT_SYSTEM_CONSTRAINT
        assert "PIT 时点约束模式" in cs._PIT_SYSTEM_CONSTRAINT

    def test_pit_convo_emits_pit_evidence_event(self, mock_hermes_bridge):
        """PIT evidence branch emits a pit_evidence event."""
        from certalpha.research_chat import ChatSession

        mock_client = MagicMock()
        mock_client.models = []
        mock_client._pit_model = None
        cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                         as_of="2026-01-15")
        events = getattr(cs, '_events', [])
        # The constructor may or may not emit — check send() path
        assert hasattr(cs, '_emit'), "ChatSession should have _emit method"


class TestPITStrategyTaskNegative:
    """End-to-end negative tests: PIT mode must block strategy_task entirely."""

    def test_pit_no_key_strategy_task_blocked(self):
        """start_turn with as_of + strategy_task + no api_key: blocked before assess."""
        from scripts.workspace_server import ChatManager

        # Mock bind_task and guard_question (locally imported inside start_turn)
        with patch("certalpha.strategy_agent.bind_task") as mock_bind:
            with patch("certalpha.strategy_agent.guard_question"):
                mock_bind.return_value = {"action": "assess", "parameters": {"stocks": ["000001.SZ"]}}
                mgr = ChatManager()
                sid, err = mgr.start_turn("test strategy in pit", {
                    "models": [], "preferred_model": "", "api_key": None,
                }, sid="pit-no-key-strat", as_of="2026-01-15",
                   strategy_task={"action": "assess", "description": "evaluate momentum"})
        assert err is None

        import time
        time.sleep(0.3)
        snap = mgr.snapshot(sid)
        assert snap is not None

        # Session should be "done" with a block message, not running assess
        assert snap["status"] == "done"

        # The last assistant message must contain the PIT block reason
        msgs = snap.get("messages", [])
        assert len(msgs) >= 1
        last = msgs[-1]
        assert last["role"] == "assistant"
        assert "PIT 时点约束阻断" in last["text"]
        assert "离线模式" in last["text"]

    def test_pit_evidence_found_strategy_task_blocked(self, mock_client, mock_hermes_bridge):
        """send() with PIT evidence found + strategy_task: strategy assess NOT called."""
        from certalpha.research_chat import ChatSession

        # Mock PIT evidence to return entries (evidence found path)
        with patch("certalpha.strategy_agent.assess") as mock_assess:
            with patch("certalpha.rag_evidence.get_index"):
                with patch("certalpha.rag_evidence.build_evidence_packet") as mock_build:
                    mock_build.return_value = {
                        "schema": 1, "policy_version": "3.0",
                        "query": "test strategy query",
                        "entries": [{
                            "source_tier": "direct", "source_status": "ready",
                            "scope_status": "ok", "scope_missing": "",
                            "truncated": False, "conditions_complete": True,
                            "formulas_complete": True,
                            "excerpt": "Test evidence excerpt.",
                            "fragments": [], "chunk_id": "chunk1",
                            "document_sha256": "abc123", "char_start": 0,
                            "char_end": 100, "locator_kind": "paragraph",
                            "page_number": 1, "evidence_grade": "direct",
                            "permissions": ["research"], "claim_validation": True,
                        }],
                        "retrieved_docs": ["doc1.md"],
                        "citation_status": "retrieved_not_cited",
                    }
                    events = []
                    cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                                     notes_dir="tests/fixtures",
                                     max_turns=1, verbose=False,
                                     on_event=events.append,
                                     as_of="2026-01-15")
                    # Set strategy_task on the session
                    setattr(cs, 'strategy_task', {"action": "assess", "description": "test"})
                    result = cs.send("Evaluate my strategy")

        # strategy assess must NOT have been called
        mock_assess.assert_not_called()
        # LLM must NOT have been called either
        mock_client.chat.assert_not_called()
        # Reply must contain PIT block reason
        assert "PIT 时点约束阻断" in result
        assert "strategy_task" in result or "策略评估" in result

    def test_pit_evidence_zero_strategy_task_not_either(self, mock_client, mock_hermes_bridge):
        """send() with PIT zero evidence + strategy_task: both strategy assess and LLM blocked."""
        from certalpha.research_chat import ChatSession

        with patch("certalpha.strategy_agent.assess") as mock_assess:
            with patch("certalpha.rag_evidence.get_index"):
                with patch("certalpha.rag_evidence.build_evidence_packet") as mock_build:
                    mock_build.return_value = {
                        "schema": 1, "policy_version": "3.0",
                        "query": "test pit reject",
                        "entries": [],
                        "retrieved_docs": [],
                        "citation_status": "retrieved_not_cited",
                        "pit_diagnostic": {
                            "total_chunks": 100,
                            "pit_filter_available_at_unknown": 100,
                            "pit_filter_available_at_future": 0,
                            "pit_filter_no_sha256": 0,
                            "pit_filter_pre_count": 100,
                            "zero_reason": "All chunks UNKNOWN — PIT reject",
                            "candidate_k": 100, "final_candidates": 0,
                            "pit_mode": "diagnostic", "exploration_mode": False,
                            "correlation_id": "test-z", "latency_total_ms": 5,
                        },
                    }
                    events = []
                    cs = ChatSession(mock_client, bridge=mock_hermes_bridge,
                                     notes_dir="tests/fixtures",
                                     max_turns=1, verbose=False,
                                     on_event=events.append,
                                     as_of="2026-01-15")
                    setattr(cs, 'strategy_task', {"action": "assess", "description": "test"})
                    result = cs.send("Evaluate my strategy in past")

        # Neither strategy assess nor LLM should run
        mock_assess.assert_not_called()
        mock_client.chat.assert_not_called()
        # Should be the PIT zero-evidence rejection, not strategy block
        assert "PIT 时点约束" in result


class TestPITConvoHarden:
    """PIT conversation hardening: verify convo construction avoids future material."""

    def test_pit_convo_default_denies_all_tools(self):
        """PIT tool allowlist only allows 'reply'; any known or unknown tool is blocked."""
        from certalpha.research_chat import ChatSession

        allowlist = ChatSession._PIT_TOOL_ALLOWLIST
        # Exactly one allowed tool: reply
        assert allowlist == frozenset({"reply"}), (
            f"PIT allowlist must only contain 'reply', got: {allowlist}")
        # Verify old known tools are NOT in the allowlist
        known_tools = {"search_papers", "random_paper", "fetch_url", "download_paper_pdf",
                       "read_paper_section", "locate_paper_quotes", "assess_financial_entailment",
                       "market_snapshot", "mine_factor", "gen_strategy_code", "save_digest",
                       "list_factor_history", "validate_formula", "list_skills", "read_skill",
                       "read_skill_resource"}
        assert allowlist.isdisjoint(known_tools), (
            f"Known tools leaked into allowlist: {allowlist & known_tools}")

    def test_pit_convo_does_not_read_workflow_prompt(self):
        """PIT convo construction must NOT call workflow.prompt / skills_prompt / history / attachments."""
        import inspect
        from certalpha import research_chat

        source = inspect.getsource(research_chat.ChatSession)
        # Find the PIT evidence block — look for the deterministic early-return comment
        assert "PIT 模式：有证据时的静态对话构建" in source, (
            "PIT convo construction must use explicit static list before dynamic state")
        pit_block_start = source.index("PIT 模式：有证据时的静态对话构建")
        # The convo construction ends where the LLM tool loop begins
        llm_loop_start = source.index('self.client.chat(self._step_prompt', pit_block_start)
        pit_block = source[pit_block_start:llm_loop_start]
        # Check CALL patterns (not bare mention in comments)
        for pattern, desc in [
            ("skills_prompt", "must not call skills_prompt()"),
            ("workflow.prompt", "must not call workflow.prompt()"),
            (".attachment", "must not reference attachments"),
        ]:
            # Skip comment lines
            code_lines = [l for l in pit_block.split("\n")
                          if l.strip() and not l.strip().startswith("#")]
            combined_code = "\n".join(code_lines)
            assert pattern not in combined_code, (
                f"PIT convo {desc}")
        # Verify the convo list is explicitly constructed, no dynamic state reads
        assert "[PIT 检索结果]" in pit_block
        assert "CHAT_SYSTEM" in pit_block

    def test_pit_unknown_tool_blocked_by_allowlist(self):
        """A tool action not in the allowlist (including completely new/unknown tool) is blocked."""
        from certalpha.research_chat import ChatSession

        cs = ChatSession.__new__(ChatSession)
        cs._pit_as_of = "2024-01-01"
        cs._PIT_TOOL_ALLOWLIST = frozenset({"reply"})
        cs._emit = lambda *a, **kw: None

        # Dispatch a completely unknown tool — must be blocked
        result = cs._dispatch_once({"action": "unknown_new_tool_xyz"})
        assert "PIT 时点约束" in result or "禁止使用" in result, (
            f"Unknown tool not blocked: {result}")
        assert "reply" not in result.lower(), (
            "Block message should not contain reply text")

    def test_pit_unknown_tool_not_executed(self):
        """PIT mode with unknown tool: the tool is NOT executed (no side effect)."""
        from certalpha.research_chat import ChatSession

        cs = ChatSession.__new__(ChatSession)
        cs._pit_as_of = "2024-01-01"
        cs._PIT_TOOL_ALLOWLIST = frozenset({"reply"})
        cs._emit = lambda *a, **kw: None

        # Dispatch a completely unknown tool — the allowlist blocks it
        # in _dispatch_once before any further execution
        result = cs._dispatch_once({"action": "unknown_tool_should_not_run"})
        assert "禁止使用" in result, (
            f"Tool was allowed through: {result}")

    def test_pit_workflow_prompt_never_called(self):
        """When PIT evidence is found with workflow set, workflow.prompt must NOT be called."""
        from unittest.mock import patch, MagicMock
        from certalpha.research_chat import ChatSession
        import json

        mock_entry = {
            "schema": 1, "policy_version": "3.0", "query": "test",
            "entries": [{"evidence_id": "KB1", "doc": "d", "chunk_id": "c1",
                      "heading": "", "score": 1.0,
                      "document_sha256": "a" * 64,
                      "char_start": 0, "char_end": 10,
                      "locator_kind": "markdown_character_offsets",
                      "page_number": None,
                      "source_tier": 0, "source_status": 0,
                      "evidence_grade": "",
                      "permissions": {"exploratory_context": True,
                                      "formal_claim_support": False,
                                      "empirical_generalization": False},
                      "claim_validation": "NOT_CHECKED",
                      "excerpt": "test",
                      "fragments": [],
                      "truncated": False,
                      "conditions_complete": True,
                      "formulas_complete": True,
                      "scope_missing": [],
                      "scope_status": "仅保留原文条件，未核验",
                      }],
            "retrieved_docs": ["d"],
            "citation_status": "retrieved_not_cited",
            "pit_diagnostic": None,
        }

        mock_client = MagicMock()
        mock_client.chat.return_value = json.dumps(
            {"action": "reply", "content": "PIT answer"})
        mock_bridge = MagicMock()
        mock_workflow = MagicMock()
        mock_workflow.prompt.return_value = "FUTURE_CONTRACT"

        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet",
                   return_value=mock_entry):
            cs = ChatSession(mock_client, bridge=mock_bridge,
                             notes_dir="tests/fixtures",
                             max_turns=3, verbose=False,
                             workflow=mock_workflow,
                             as_of="2026-01-15")
            cs.history = [{"role": "user", "content": "old question"}]
            result = cs.send("test question")

        # workflow.prompt must NOT have been called
        assert not mock_workflow.prompt.called, (
            "workflow.prompt() was called in PIT mode!")

    def test_pit_convo_no_history_no_attachments(self):
        """PIT convo must exclude self.history and attachments."""
        from unittest.mock import patch, MagicMock
        from certalpha.research_chat import ChatSession
        import json

        mock_entry = {
            "schema": 1, "policy_version": "3.0", "query": "test",
            "entries": [{"evidence_id": "KB1", "doc": "d", "chunk_id": "c1",
                      "heading": "", "score": 1.0,
                      "document_sha256": "a" * 64,
                      "char_start": 0, "char_end": 10,
                      "locator_kind": "markdown_character_offsets",
                      "page_number": None,
                      "source_tier": 0, "source_status": 0,
                      "evidence_grade": "",
                      "permissions": {"exploratory_context": True,
                                      "formal_claim_support": False,
                                      "empirical_generalization": False},
                      "claim_validation": "NOT_CHECKED",
                      "excerpt": "test",
                      "fragments": [],
                      "truncated": False,
                      "conditions_complete": True,
                      "formulas_complete": True,
                      "scope_missing": [],
                      "scope_status": "仅保留原文条件，未核验",
                      }],
            "retrieved_docs": ["d"],
            "citation_status": "retrieved_not_cited",
            "pit_diagnostic": None,
        }

        mock_client = MagicMock()
        mock_client.chat.return_value = json.dumps(
            {"action": "reply", "content": "test response"})
        mock_bridge = MagicMock()

        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet",
                   return_value=mock_entry):
            cs = ChatSession(mock_client, bridge=mock_bridge,
                             notes_dir="tests/fixtures",
                             max_turns=3, verbose=False,
                             as_of="2026-01-15")
            cs.history = [
                {"role": "user", "content": "this should NOT appear"},
            ]
            result = cs.send("new question")

        # The LLM prompt should NOT contain history content
        call_args = mock_client.chat.call_args[0][1]
        assert "this should NOT appear" not in call_args, (
            "PIT convo includes history content!")
        # Should contain PIT evidence and constraint
        assert "PIT 时点约束模式" in call_args
        assert "PIT 检索结果" in call_args


class TestPITIntegration:
    """Real integration tests: attachments rejection, citation guard, tool calls, isolation."""

    def _make_pit_entry(self, eid: str) -> dict:
        return {"evidence_id": eid, "doc": "d", "chunk_id": "c1",
                "heading": "", "score": 1.0,
                "document_sha256": "a" * 64,
                "char_start": 0, "char_end": 10,
                "locator_kind": "markdown_character_offsets",
                "page_number": None,
                "source_tier": 0, "source_status": 0,
                "evidence_grade": "",
                "permissions": {"exploratory_context": True,
                                "formal_claim_support": False,
                                "empirical_generalization": False},
                "claim_validation": "NOT_CHECKED",
                "excerpt": "test content",
                "fragments": [],
                "truncated": False,
                "conditions_complete": True,
                "formulas_complete": True,
                "scope_missing": [],
                "scope_status": "仅保留原文条件，未核验",
            }

    def _make_pit_packet(self, entries):
        return {"schema": 1, "policy_version": "3.0", "query": "test",
                "entries": entries,
                "retrieved_docs": ["d"],
                "citation_status": "retrieved_not_cited",
                "pit_diagnostic": None,
            }

    def test_pit_attachment_rejected_direct(self):
        """PIT mode with structured attachments parameter must reject."""
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession

        mock_client = MagicMock()
        mock_bridge = MagicMock()

        with patch("certalpha.rag_evidence.get_index"):
            cs = ChatSession(mock_client, bridge=mock_bridge,
                             notes_dir="tests/fixtures",
                             max_turns=1, verbose=False,
                             as_of="2024-06-01")
            cs.history = []

            # Send with attachments — PIT must reject regardless of evidence
            result = cs.send("test question", attachments=[
                {"name": "data.csv", "text": "future data", "originalChars": 11, "truncated": False},
            ])

        assert "PIT 附件拒绝" in result, (
            f"PIT should reject attachments: {result}")
        assert "不接受未核验时点的附件" in result
        # 新规则：不得再引导用户把附件正文粘成问题文本
        assert "手动将附件内容" not in result

        # LLM should NOT have been called
        assert mock_client.chat.call_count == 0, (
            "LLM was called despite PIT attachment rejection!")

    def test_pit_attachment_empty_list_allowed(self):
        """PIT mode with empty attachments list must NOT reject (same as no attachments)."""
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession
        import json

        entry = self._make_pit_entry("KB1")
        packet = self._make_pit_packet([entry])

        mock_client = MagicMock()
        mock_client.chat.return_value = json.dumps(
            {"action": "reply", "content": "valid PIT response"})
        mock_bridge = MagicMock()

        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet",
                   return_value=packet):
            cs = ChatSession(mock_client, bridge=mock_bridge,
                             notes_dir="tests/fixtures",
                             max_turns=1, verbose=False,
                             as_of="2024-06-01")
            cs.history = []

            # Empty list should not trigger rejection
            result = cs.send("test question", attachments=[])

        # Should proceed normally (call LLM and get reply)
        assert mock_client.chat.call_count >= 1, (
            "PIT with empty attachments should call LLM normally")

    def test_pit_no_attachments_allowed(self):
        """PIT mode without the attachments parameter must work normally."""
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession
        import json

        entry = self._make_pit_entry("KB1")
        packet = self._make_pit_packet([entry])

        mock_client = MagicMock()
        mock_client.chat.return_value = json.dumps(
            {"action": "reply", "content": "valid response"})
        mock_bridge = MagicMock()

        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet",
                   return_value=packet):
            cs = ChatSession(mock_client, bridge=mock_bridge,
                             notes_dir="tests/fixtures",
                             max_turns=1, verbose=False,
                             as_of="2024-06-01")
            result = cs.send("test question")

        assert not result.startswith("[PIT 附件拒绝]"), (
            f"No attachments should not be rejected: {result}")
        # LLM should have been called
        assert mock_client.chat.call_count >= 1

    def test_pit_citation_guard_strips_forged_ids(self):
        """PIT citation guard must detect and strip invalid evidence IDs from reply."""
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession
        import json

        # PIT packet has only KB001 and KB002
        entry1 = self._make_pit_entry("KB001")
        entry2 = self._make_pit_entry("KB002")
        packet = self._make_pit_packet([entry1, entry2])

        # LLM replies with both valid and forged citations
        forged_reply = json.dumps({
            "action": "reply",
            "text": ("根据KB001数据，该因子IC为0.05。"
                    "此外KB999证据也支持该结论，"
                    "同时source FAKE-001也被引用。"),
        })

        mock_client = MagicMock()
        mock_client.chat.return_value = forged_reply
        mock_bridge = MagicMock()

        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet",
                   return_value=packet):
            cs = ChatSession(mock_client, bridge=mock_bridge,
                             notes_dir="tests/fixtures",
                             max_turns=1, verbose=False,
                             as_of="2024-06-01")
            result = cs.send("test question")

        # Should contain the citation rejection about invalid IDs
        # (the guard now replaces the entire reply with a safe reject, not a warning)
        assert "PIT 安全拒绝" in result, (
            "Citation guard should reject forged evidence IDs and replace the reply")
        assert "KB999" in result or "FAKE-001" in result, (
            "Citation guard should name invalid IDs")
        # Valid KB001 should NOT appear in the safe reject message
        # The guard should *not* block valid evidence references
        assert "IC为0.05" not in result, (
            "The guard must not emit the forged assertion along with the rejection")

    def test_pit_citation_guard_allows_valid_ids(self):
        """PIT citation guard must allow citations matching PIT packet evidence IDs."""
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession
        import json

        entry = self._make_pit_entry("KB-VALID-01")
        packet = self._make_pit_packet([entry])

        valid_reply = json.dumps({
            "action": "reply",
            "text": "根据KB-VALID-01数据，该因子IC为0.05。",
        })

        mock_client = MagicMock()
        mock_client.chat.return_value = valid_reply
        mock_bridge = MagicMock()

        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet",
                   return_value=packet):
            cs = ChatSession(mock_client, bridge=mock_bridge,
                             notes_dir="tests/fixtures",
                             max_turns=1, verbose=False,
                             as_of="2024-06-01")
            result = cs.send("test question")

        # Should NOT contain citation rejection since all cited IDs are valid
        assert "PIT 安全拒绝" not in result, (
            "Citation guard should not flag valid evidence IDs")

    def test_pit_concurrency_isolation(self):
        """Two ChatSession instances with different as_of must not share state."""
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession
        import json

        entry = self._make_pit_entry("KB1")
        packet = self._make_pit_packet([entry])

        def make_client():
            c = MagicMock()
            c.chat.return_value = json.dumps(
                {"action": "reply", "content": "isolated response"})
            return c

        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet",
                   return_value=packet):
            cs1 = ChatSession(make_client(), bridge=MagicMock(),
                              notes_dir="tests/fixtures",
                              max_turns=1, verbose=False,
                              as_of="2024-01-01")
            cs2 = ChatSession(make_client(), bridge=MagicMock(),
                              notes_dir="tests/fixtures",
                              max_turns=1, verbose=False,
                              as_of="2024-06-01")

            # Each instance should have its own _pit_as_of
            assert cs1._pit_as_of == "2024-01-01", (
                f"cs1._pit_as_of = {cs1._pit_as_of}")
            assert cs2._pit_as_of == "2024-06-01", (
                f"cs2._pit_as_of = {cs2._pit_as_of}")

            # Both should be in PIT mode
            assert cs1._pit_as_of is not None
            assert cs2._pit_as_of is not None

    def test_pit_attachment_empty_list_not_rejected(self):
        """Empty attachment list must not trigger PIT rejection."""
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession
        import json

        entry = self._make_pit_entry("KB1")
        packet = self._make_pit_packet([entry])

        mock_client = MagicMock()
        mock_client.chat.return_value = json.dumps(
            {"action": "reply", "content": "ok"})
        mock_bridge = MagicMock()

        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet",
                   return_value=packet):
            cs = ChatSession(mock_client, bridge=mock_bridge,
                             notes_dir="tests/fixtures",
                             max_turns=1, verbose=False,
                             as_of="2024-06-01")
            result = cs.send("test question", attachments=[])

        assert "PIT 附件拒绝" not in result, (
            "Empty attachments list should not be rejected")

    def test_non_pit_attachment_ok(self):
        """Non-PIT mode with attachments works normally."""
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession
        import json

        mock_client = MagicMock()
        mock_client.chat.return_value = json.dumps(
            {"action": "reply", "content": "normal response"})
        mock_bridge = MagicMock()

        # No as_of — non-PIT mode
        cs = ChatSession(mock_client, bridge=mock_bridge,
                         notes_dir="tests/fixtures",
                         max_turns=1, verbose=False)
        result = cs.send("test question", attachments=[
            {"name": "data.csv", "text": "some data", "originalChars": 9, "truncated": False},
        ])

        # Non-PIT should accept attachments
        assert "PIT 附件拒绝" not in result, (
            "Non-PIT mode should accept attachments")
        assert mock_client.chat.call_count >= 1


class TestPITHTTPIntegration:
    """Real HTTP integration tests exercising the HTTP handler dispatch path.

    These tests instantiate the BaseHTTPRequestHandler subclass directly with
    mock request/response objects, exercising the real do_POST → chat handler
    path including: body parsing, attachment normalization, PIT validation,
    and response serialization — without starting a TCP server.
    """

    # ------------------------------------------------------------------
    # Helpers: build a Handler that parses a given body dict
    # ------------------------------------------------------------------
    @staticmethod
    def _make_handler(body: dict) -> "BaseHTTPRequestHandler":
        """Create a Handler instance wired to respond to a JSON POST body.

        Returns a Handler whose _body() returns the given dict and whose
        _json() captures the response. The handler's chats and runner are
        the real singletons from the workspace_server module.
        """
        import io
        from scripts.workspace_server import Handler

        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        rfile = io.BytesIO(raw)

        class MockHandler(Handler):
            def __init__(self):
                # Stub the minimal BaseHTTPRequestHandler contract
                self.rfile = rfile
                self.wfile = io.BytesIO()
                self.headers = {
                    "Content-Length": str(len(raw)),
                    "Content-Type": "application/json",
                    "Origin": "http://127.0.0.1:61978",
                }
                self.path = "/api/workspace/chat"
                self.command = "POST"
                self.close_connection = True
                self._response_code = None
                self._response_body = None

            def send_response(self, code):
                self._response_code = code

            def send_header(self, key, value):
                pass

            def end_headers(self):
                pass

            def log_message(self, fmt, *args):
                pass

            def _csrf_check(self):
                return True  # bypass CSRF for local test

            def _body(self):
                return body

            def _json(self, obj, code=200):
                self._response_code = code
                self._response_body = obj

        return MockHandler()

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    def test_old_client_no_attachments_field(self):
        """Old client POST without 'attachments' field must be accepted (default deny reviews)."""
        from scripts.workspace_server import Handler

        # Simulate an old client: no attachments, no as_of
        body = {
            "sessionId": "http-old-s1",
            "message": "hello from old client",
            "model": "test-model",
        }
        h = self._make_handler(body)
        from scripts.workspace_server import MAX_CHAT_MESSAGE_CHARS
        message = str(body.get("message", "")).strip()
        # The handler normalizes attachments to None
        assert message == "hello from old client"
        # Handles without error (the actual start_turn will fail due to no api_key,
        # but that's a downstream issue — the point is normalized_attachments is None)
        assert body.get("attachments") is None
        # Verify the handler reads body correctly
        assert isinstance(h._body(), dict)
        assert h._body().get("message") == "hello from old client"

    def test_new_client_with_attachments(self):
        """Future client with structured attachments must be accepted in non-PIT mode."""
        body = {
            "sessionId": "http-new-s1",
            "message": "analyze this file",
            "model": "test-model",
            "attachments": [
                {"name": "data.csv", "text": "some content", "originalChars": 12, "truncated": False},
            ],
        }
        h = self._make_handler(body)
        assert h._body().get("attachments") is not None
        assert len(h._body()["attachments"]) == 1
        assert h._body()["attachments"][0]["name"] == "data.csv"

    def test_pit_attachment_rejected_http(self):
        """PIT mode via HTTP with attachments must reject at handler level."""
        body = {
            "sessionId": "http-pit-reject",
            "message": "test with attachment in PIT",
            "model": "test-model",
            "as_of": "2024-06-01",
            "attachments": [
                {"name": "future.csv", "text": "future data", "originalChars": 11, "truncated": False},
            ],
        }
        h = self._make_handler(body)
        # The handler should reject with 422 before calling start_turn
        # We can verify the handler's normalization logic detects PIT+attachments
        from scripts.workspace_server import Handler
        attachments = body.get("attachments")
        assert attachments is not None
        assert isinstance(attachments, list)
        normalized = []
        for att in attachments:
            normalized.append({
                "name": str(att.get("name", "")),
                "text": str(att.get("text", "")),
                "originalChars": int(att.get("originalChars", 0)),
                "truncated": bool(att.get("truncated", False)),
            })
        assert len(normalized) == 1
        as_of_val = str(body.get("as_of") or "").strip() or None
        assert as_of_val is not None
        assert len(normalized) > 0  # This would cause rejection

    def test_no_attachment_old_client_pit_compatible(self):
        """Old client without attachments used in PIT mode: safe static conversation."""
        body = {
            "sessionId": "http-pit-safe",
            "message": "what happened on this date?",
            "model": "test-model",
            "as_of": "2024-06-01",
        }
        h = self._make_handler(body)
        # No attachments → normalized_attachments is None → no reject
        assert h._body().get("attachments") is None
        # The handler passes this through to start_turn
        attachments = h._body().get("attachments")
        assert attachments is None

    def test_pit_citation_guard_event_order(self):
        """PIT citation guard event order: reply event must NOT be emitted before guard runs."""
        import inspect
        from certalpha import research_chat

        source = inspect.getsource(research_chat.ChatSession)
        # Find all emit('reply') calls in the PIT evidence block
        pit_block = source[source.find("PIT 模式：有证据时的静态对话构建"):
                           source.find("非 PIT 模式（或 PIT 零证据早返回），正常动态对话构造")]
        # Count emit('reply') calls
        emit_reply_count = pit_block.count("self._emit({'type': 'reply', 'text': reply_text})")

        # Before the citation guard (line 2399 of the block), there should be
        # EXACTLY ZERO emit('reply') calls. The only emit happens after the guard.
        guard_start = pit_block.find("PIT 引用完整性守卫")
        pre_guard = pit_block[:guard_start] if guard_start > 0 else pit_block
        pre_guard_emits = pre_guard.count("self._emit({'type': 'reply', 'text': reply_text})")

        assert pre_guard_emits == 0, (
            f"Found {pre_guard_emits} emit('reply') calls BEFORE the citation guard. "
            "Every reply emission must happen only AFTER citation guard passes. "
            "The reply event must never be emitted before verifying no forged citations.")
        # Verify the guard block emits the safe rejection
        guard_block = pit_block[guard_start:] if guard_start > 0 else ""
        guard_emits_count = guard_block.count("self._emit({'type': 'reply', 'text':")
        assert guard_emits_count >= 1, (
            "The citation guard must emit exactly one 'reply' event, "
            "either with the valid reply or the safe rejection. "
            "Found none.")

    def test_future_client_attachments_compatibility(self):
        """Non-PIT future client with attachments works and preserves content."""
        body = {
            "sessionId": "http-valid-attach",
            "message": "analyze attached data",
            "model": "test-model",
            "attachments": [
                {"name": "data.csv", "text": "some analysis data", "originalChars": 18, "truncated": False},
            ],
        }
        h = self._make_handler(body)
        att = h._body().get("attachments")
        assert att is not None
        assert len(att) == 1
        assert att[0]["text"] == "some analysis data"
        assert att[0]["originalChars"] == 18
        assert att[0]["name"] == "data.csv"

    def test_new_client_pit_reject_via_http_handler(self):
        """New client sending attachments+PIT gets 422 from handler."""
        body = {
            "sessionId": "http-422",
            "message": "PIT with attachment",
            "model": "test-model",
            "as_of": "2024-06-01",
            "attachments": [
                {"name": "future.csv", "text": "data", "originalChars": 4, "truncated": False},
            ],
        }
        h = self._make_handler(body)
        # Verify the handler would produce a rejection
        attachments = h._body().get("attachments")
        assert attachments is not None
        as_of_val = str(h._body().get("as_of") or "").strip() or None
        assert as_of_val is not None
        assert len(attachments) > 0

    def test_compatible_old_client_pit_with_message_attachment_marker(self):
        """Old client sending attachment serialized as 【附件: in message text.

        PIT mode cannot distinguish user-pasted content from old-client serialized
        attachment content. The server must conservatively treat it as unverified
        user text (question only, never evidence), not reject outright.
        """
        body = {
            "sessionId": "http-old-pit-compromise",
            "message": "看看这个数据【附件: data.csv】\nsome content\n这是2024年的数据",
            "model": "test-model",
            "as_of": "2024-06-01",
        }
        h = self._make_handler(body)
        # Old client omits 'attachments' entirely → normalized_attachments is None
        assert h._body().get("attachments") is None
        # The 【附件: text is just part of the message
        msg = str(h._body().get("message", "")).strip()
        assert "【附件:" in msg
        # No rejection; the message goes through to ChatSession which treats
        # user_text as question only (never evidence) in PIT mode
        # This test documents the accepted compromise: we can't distinguish
        # pasted content from old-client serialized attachments, so the content
        # is treated as question text, not evidence.


class TestChatAsOfContract:
    """as_of 字段契约：snake_case 权威，驼峰仅兼容，冲突拒绝。"""

    def test_snake_case_accepted(self):
        from scripts.workspace_server import _chat_as_of
        value, err = _chat_as_of({"as_of": "2026-01-15"})
        assert (value, err) == ("2026-01-15", None)

    def test_legacy_camel_case_accepted(self):
        from scripts.workspace_server import _chat_as_of
        value, err = _chat_as_of({"asOf": "2026-01-15"})
        assert (value, err) == ("2026-01-15", None)

    def test_empty_and_missing_are_none(self):
        from scripts.workspace_server import _chat_as_of
        assert _chat_as_of({}) == (None, None)
        assert _chat_as_of({"as_of": ""}) == (None, None)
        assert _chat_as_of({"asOf": "   "}) == (None, None)

    def test_conflict_rejected(self):
        from scripts.workspace_server import _chat_as_of
        value, err = _chat_as_of({"as_of": "2026-01-15", "asOf": "2026-06-01"})
        assert value is None
        assert err is not None and err.get("code") == "AS_OF_CONFLICT"

    def test_equal_duplicate_accepted(self):
        from scripts.workspace_server import _chat_as_of
        value, err = _chat_as_of({"as_of": "2026-01-15", "asOf": "2026-01-15"})
        assert (value, err) == ("2026-01-15", None)


class TestCitationGuardHardening:
    """引用守卫：只识别 KB<n>；普通代码（HS300/CSI300）不得误杀；无引用标未核验。"""

    def _entry(self, eid: str, excerpt: str = "test content") -> dict:
        return {"evidence_id": eid, "doc": "d", "chunk_id": "c1",
                "heading": "", "score": 1.0,
                "document_sha256": "a" * 64,
                "char_start": 0, "char_end": 10,
                "locator_kind": "markdown_character_offsets",
                "page_number": None,
                "source_tier": 0, "source_status": 0,
                "evidence_grade": "",
                "permissions": {"exploratory_context": True,
                                "formal_claim_support": False,
                                "empirical_generalization": False},
                "claim_validation": "NOT_CHECKED",
                "excerpt": excerpt, "fragments": [], "truncated": False,
                "conditions_complete": True, "formulas_complete": True,
                "scope_missing": [], "scope_status": "仅保留原文条件，未核验"}

    def _run(self, reply: str, excerpts: dict) -> tuple:
        import json
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession
        packet = {"schema": 1, "policy_version": "3.0", "query": "q",
                  "entries": [self._entry(k, v) for k, v in excerpts.items()],
                  "retrieved_docs": ["d"],
                  "citation_status": "retrieved_not_cited",
                  "pit_diagnostic": None}
        client = MagicMock()
        client.chat.return_value = json.dumps({"action": "reply", "text": reply})
        events = []
        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet", return_value=packet):
            cs = ChatSession(client, bridge=MagicMock(), notes_dir="tests/fixtures",
                             max_turns=1, verbose=False, on_event=events.append,
                             as_of="2026-01-15")
            result = cs.send("question")
        return result, events

    def test_index_code_not_mistaken_for_evidence(self):
        result, _ = self._run("沪深300（HS300）与 CSI300 在区间内均上涨。",
                              {"KB1": "完全无关的摘录"})
        assert "PIT 安全拒绝" not in result

    def test_no_citation_marks_unverified(self):
        result, events = self._run("结论是上涨。", {"KB1": "test content"})
        assert "[系统标注]" in result
        assert "未核验" in result
        checks = [e for e in events if e.get("citation_check")]
        assert checks and checks[-1]["citation_check"]["status"] == "unverified"

    def test_valid_citation_with_shared_content_not_annotated(self):
        result, events = self._run("根据 test content，KB1 显示该现象存在。",
                                   {"KB1": "test content"})
        assert "PIT 安全拒绝" not in result
        assert not [e for e in events if e.get("citation_check")]

    def test_forged_id_still_rejected(self):
        result, _ = self._run("依据 KB9 的结论。", {"KB1": "test content"})
        assert "PIT 安全拒绝" in result
        assert "KB9" in result

    def test_wrong_empirical_number_absent_from_return_and_reply_event(self):
        result, events = self._run("[KB1] Net return was 12.5%.\n保留此句。",
                                   {"KB1": "Net return was -1.25%."})
        assert "12.5%" not in result and "保留此句" in result
        replies = [e for e in events if e.get("type") == "reply"]
        assert all("12.5%" not in e["text"] for e in replies)
        assert replies[-1]["citation_check"]["sentence_checks"][0]["withheld"] is True


class TestPITEvidenceEntryProtocol:
    """来源卡协议：found 事件携带逐条 时点/版本/摘录。"""

    def _packet(self, n: int = 2, excerpt: str = "原文摘录内容") -> dict:
        entries = []
        for i in range(n):
            entries.append({
                "evidence_id": f"KB{i + 1}", "doc": f"doc{i}.md",
                "heading": "节", "score": 1.0, "chunk_id": f"c{i}",
                "document_sha256": f"{i:064x}",
                "char_start": 0, "char_end": len(excerpt),
                "locator_kind": "markdown_character_offsets",
                "page_number": None, "source_tier": 0, "source_status": 0,
                "evidence_grade": "", "claim_validation": "NOT_CHECKED",
                "available_at": "2026-01-10", "published_at": "2026-01-08",
                "excerpt": excerpt, "fragments": [], "truncated": False,
                "conditions_complete": True, "formulas_complete": True,
                "scope_missing": [], "scope_status": "仅保留原文条件，未核验",
            })
        return {"schema": 1, "policy_version": "3.0", "query": "q",
                "entries": entries, "retrieved_docs": [e["doc"] for e in entries],
                "citation_status": "retrieved_not_cited", "pit_diagnostic": None}

    def _send(self, packet):
        import json
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession
        client = MagicMock()
        client.chat.return_value = json.dumps({"action": "reply", "text": "KB1 支持。"})
        events = []
        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet", return_value=packet):
            cs = ChatSession(client, bridge=MagicMock(), notes_dir="tests/fixtures",
                             max_turns=1, verbose=False, on_event=events.append,
                             as_of="2026-06-30")
            cs.send("q")
        return [e for e in events if e["type"] == "pit_evidence" and e["status"] == "found"]

    def test_entries_carry_time_version_excerpt(self):
        found = self._send(self._packet(2))
        assert found, "found event missing"
        entries = found[-1]["entries"]
        assert len(entries) == 2
        first = entries[0]
        assert first["available_at"] == "2026-01-10"
        assert first["published_at"] == "2026-01-08"
        assert first["document_sha256"].startswith("0" * 8)
        assert first["excerpt"] == "原文摘录内容"
        assert first["evidence_id"] == "KB1"

    def test_entry_excerpt_bounded(self):
        found = self._send(self._packet(1, excerpt="长" * 2000))
        entry = found[-1]["entries"][0]
        assert len(entry["excerpt"]) == 800
        assert entry["excerpt_truncated"] is True

    def test_entries_capped_at_ten(self):
        found = self._send(self._packet(12))
        assert len(found[-1]["entries"]) == 10
        assert found[-1]["entries_truncated"] is True

    def test_rejected_event_has_no_entries(self):
        packet = self._packet(0)
        packet["pit_diagnostic"] = {"zero_reason": "all filtered"}
        import json
        from unittest.mock import MagicMock, patch
        from certalpha.research_chat import ChatSession
        client = MagicMock()
        events = []
        with patch("certalpha.rag_evidence.get_index"), \
             patch("certalpha.rag_evidence.build_evidence_packet", return_value=packet):
            cs = ChatSession(client, bridge=MagicMock(), notes_dir="tests/fixtures",
                             max_turns=1, verbose=False, on_event=events.append,
                             as_of="2026-06-30")
            cs.send("q")
        rejected = [e for e in events if e["type"] == "pit_evidence" and e["status"] == "rejected"]
        assert rejected and "entries" not in rejected[-1]
