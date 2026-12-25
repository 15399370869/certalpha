# -*- coding: utf-8 -*-
"""单次对话上下文预算：默认放开，同时保留环境变量覆盖。"""
from certalpha import chat_context

ENV_KEYS = ("CERTALPHA_CHAT_CONTEXT_WINDOW",
            "CERTALPHA_CHAT_HISTORY_RATIO",
            "CERTALPHA_CHAT_HISTORY_MAX_TOKENS")


def test_default_budget_is_opened(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    assert chat_context.context_window() == 131072
    assert chat_context.history_budget() == int(131072 * 0.6)


def test_environment_override_still_wins(monkeypatch):
    monkeypatch.setenv("CERTALPHA_CHAT_CONTEXT_WINDOW", "32768")
    monkeypatch.setenv("CERTALPHA_CHAT_HISTORY_RATIO", "0.4")
    monkeypatch.delenv("CERTALPHA_CHAT_HISTORY_MAX_TOKENS", raising=False)
    assert chat_context.history_budget() == 13107
