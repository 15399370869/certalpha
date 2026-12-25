# -*- coding: utf-8 -*-
"""对话可中断 回归测试 (2026-10-06 新增).

K1 LLMCancelled 立即抛出, 且不进模型切换链(中断≠故障)
K2 ChatSession 在中断闸置位时不再发起模型调用, 以中断说明收口
K3 ChatSession 收到 LLMCancelled 同样以中断说明收口(不冒泡成"本轮调用失败")
K4 OpenAICompatClient 在线程被标记中断时直接抛 LLMCancelled, 不发网络请求
K5 clear_cancel 后恢复正常(线程 id 复用不会带着上一轮的残留)
K6 竞速放弃: 在途 HTTP 未返回时中断, 调用方 1s 内返回(实测不等模型跑完)

全部离线: K6 用本机回环假服务(睡 3 秒), 不碰任何付费 API。
"""
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.llm_adapter import (  # noqa: E402
    AutoModelClient, LLMCancelled, OpenAICompatClient, cancelled_now,
    clear_cancel, request_cancel)
from certalpha.research_chat import ChatSession  # noqa: E402

results = []


def check(name, ok, note=""):
    results.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {note}")


# ---------------------------------------------------------------- K1
def _k1():
    """中断时 AutoModelClient 立即抛 LLMCancelled, switch_log 保持为空。"""
    calls = []

    def factory(m):
        calls.append(m)

        class C:
            def chat(self, s, u):
                return "不该被调用" if cancelled_now() else "ok"

        return C()

    cl = AutoModelClient(api_key="k", models=["m1", "m2", "m3"],
                         client_factory=factory)
    me = threading.get_ident()
    request_cancel(me)
    try:
        try:
            cl.chat("s", "u")
            check("K1 中断时不抛异常", False)
        except LLMCancelled:
            check("K1 中断抛 LLMCancelled", True)
        except Exception as e:  # noqa: BLE001
            check("K1 中断抛 LLMCancelled", False, f"(实际 {type(e).__name__})")
        check("K1 中断不进切换链", cl.switch_log == [], f"switch_log={cl.switch_log}")
        check("K1 中断不发起模型调用", calls == [], f"calls={calls}")
    finally:
        clear_cancel(me)


# ---------------------------------------------------------------- K2 / K3
class _Client:
    """桩: 可配置为正常回复 / 抛 LLMCancelled。"""

    def __init__(self, mode="reply"):
        self.mode = mode
        self.calls = 0
        self.current_model = "m1"

    def chat(self, system, user):
        self.calls += 1
        if self.mode == "cancel":
            raise LLMCancelled("已中断")
        return json.dumps({"action": "reply", "text": "正常回复"}, ensure_ascii=False)


def _k2():
    c = _Client()
    cs = ChatSession(c, verbose=False, cancel_check=lambda: True)
    out = cs.send("你好")
    check("K2 中断闸置位时不再调模型", c.calls == 0, f"calls={c.calls}")
    check("K2 以中断说明收口", "已中断" in out, f"out={out[:40]!r}")
    check("K2 用户提问已入记忆", cs.history and cs.history[0]["role"] == "user")


def _k3():
    c = _Client(mode="cancel")
    cs = ChatSession(c, verbose=False, cancel_check=lambda: True)
    try:
        out = cs.send("你好")
        check("K3 LLMCancelled 被会话层收口", "已中断" in out, f"out={out[:40]!r}")
    except LLMCancelled:
        check("K3 LLMCancelled 被会话层收口", False, "(异常冒泡)")
    except Exception as e:  # noqa: BLE001
        check("K3 LLMCancelled 被会话层收口", False, f"({type(e).__name__}: {e})")


# ---------------------------------------------------------------- K4 / K5
def _k4():
    me = threading.get_ident()
    request_cancel(me)
    try:
        cl = OpenAICompatClient(api_key="k", base_url="http://127.0.0.1:9",
                                model="m", timeout_s=5, max_retries=3)
        t0 = time.time()
        try:
            cl.chat("s", "u")
            check("K4 中断时不发请求", False)
        except LLMCancelled:
            check("K4 中断时抛 LLMCancelled", True)
            check("K4 立即返回(不走重试等待)", time.time() - t0 < 0.5,
                  f"{(time.time()-t0)*1000:.0f}ms")
        except Exception as e:  # noqa: BLE001
            check("K4 中断时抛 LLMCancelled", False, f"({type(e).__name__}: {e})")
    finally:
        clear_cancel(me)


def _k5():
    me = threading.get_ident()
    request_cancel(me)
    assert cancelled_now(), "前置: 标记应生效"
    clear_cancel(me)
    check("K5 clear_cancel 后标记清除", not cancelled_now())
    cl = _Client()
    cs = ChatSession(cl, verbose=False, cancel_check=lambda: False)
    out = cs.send("继续")
    check("K5 清除后对话恢复正常", out == "正常回复" and cl.calls == 1,
          f"out={out[:20]!r} calls={cl.calls}")


# ---------------------------------------------------------------- K6
def _k6():
    """竞速放弃: 服务端睡 3s, 中断后 1s 内返回 —— 证明不用等模型跑完。"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            time.sleep(3)
            body = json.dumps({"choices": [{"message": {"content": "慢回复"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # 静音
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    cl = OpenAICompatClient(api_key="k", base_url=f"http://127.0.0.1:{port}",
                            model="m", timeout_s=10, max_retries=1)
    box = {}

    def _run():
        me = threading.get_ident()
        box["tid"] = me
        try:
            box["out"] = cl.chat("s", "u")
        except BaseException as e:  # noqa: BLE001
            box["err"] = e

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    while "tid" not in box:
        time.sleep(0.01)
    time.sleep(0.6)          # 让请求真正在途(服务端在睡)
    t0 = time.time()
    request_cancel(box["tid"])
    th.join(3.0)
    el = time.time() - t0
    clear_cancel(box["tid"])
    srv.shutdown()
    check("K6 中断后调用方快速返回", not th.is_alive() and el < 1.0,
          f"{el*1000:.0f}ms (服务端本要睡 3s)")
    check("K6 返回的是 LLMCancelled",
          isinstance(box.get("err"), LLMCancelled),
          f"{type(box.get('err')).__name__}")
    check("K6 没拿到慢回复", "out" not in box)


for fn in (_k1, _k2, _k3, _k4, _k5, _k6):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        check(f"{fn.__name__} 未抛异常", False, f"({type(e).__name__}: {e})")

ok = sum(1 for _, o in results if o)
print(f"\n== 汇总: {ok} / {len(results)} ==")
sys.exit(0 if ok == len(results) else 1)
