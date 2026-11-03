# -*- coding: utf-8 -*-
"""阶段5 启动自检接口回归 (方案 §11.2): /api/workspace/identity 服务身份探测。"""
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import workspace_server as ws  # noqa: E402


def _fake_get(path):
    """免 socket 构造 Handler, 捕获 _json 输出。"""
    h = ws.Handler.__new__(ws.Handler)
    h.path = path
    h.rfile = io.BytesIO(b"")
    h.wfile = io.BytesIO()
    h.headers = {"Origin": "http://127.0.0.1:8600", "Host": "127.0.0.1:8600"}
    cap = {}
    h._json = lambda obj, code=200: cap.update(obj=obj, code=code)
    return h, cap


def test_identity_endpoint_answers_with_verifiable_facts():
    """§11.2: 端口占用场景的判据端点 —— 返回服务标识与版本, 无研究宣称。"""
    h, cap = _fake_get("/api/workspace/identity")
    h.do_GET()
    assert cap.get("code") == 200
    obj = cap["obj"]
    assert obj["identity"] == "certalpha-workspace"
    assert "CertAlpha" in obj["service"]
    assert obj["server_version"].startswith("CertAlphaWorkspace/")
    # 身份应答不携带任何效果/收益主张 (禁宣纪律在展示层同样成立)
    blob = json.dumps(obj, ensure_ascii=False)
    for banned in ("优于随机", "有效增量", "sharpe", "收益"):
        assert banned not in blob


def test_identity_route_is_first_and_does_not_shadow_overview():
    """identity 分支不劫持 overview; overview 仍按原样应答。"""
    h, cap = _fake_get("/api/workspace/overview")
    h.do_GET()
    assert cap.get("code") == 200
    assert "identity" not in (cap["obj"] or {}) or "service" not in cap["obj"]


def test_unknown_api_still_404():
    """未登记路径如实 404 (身份端点新增不放松路由纪律)。"""
    h, cap = _fake_get("/api/workspace/nope_identity_probe")
    h.do_GET()
    assert cap.get("code") == 404 or (cap.get("obj") or {}).get("error")


if __name__ == "__main__":
    # run_all 直跑入口: pytest 执行 + 末行 JSON 汇总 {passed,total,status}
    import json as _json
    import sys as _sys

    import pytest as _pytest

    class _Counter:
        def __init__(self):
            self.total = 0
            self.passed = 0

        def pytest_collection_finish(self, session):
            self.total = len(session.items)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed += 1

    _c = _Counter()
    _rc = _pytest.main(
        [__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
        plugins=[_c],
    )
    _ok = int(_rc) == 0 and _c.total > 0 and _c.passed == _c.total
    print(_json.dumps({"passed": _c.passed, "total": _c.total,
                       "status": "pass" if _ok else "fail"}))
    _sys.exit(0 if _ok else 1)

