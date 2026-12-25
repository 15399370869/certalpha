"""Execute the upstream developer in a separate interpreter, using the active chat provider."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]


def validate(expression, source):
    from .factor_contract import contract_violations
    from .orchestrator import compile_expression
    import pandas as pd
    try:
        if not isinstance(expression,str) or not 1<=len(expression)<=2000:
            raise ValueError("表达式长度无效")
        violations=contract_violations(expression,source)
        if violations:
            raise ValueError("字段或语法不符合数据合同 "+str(violations))
        compile_expression(SimpleNamespace(expression=expression),pd.DataFrame())
        return {"ok":True,"reason":"数据合同与 AST 编译通过，未运行回测"}
    except (ValueError,TypeError,SyntaxError,KeyError) as exc:
        return {"ok":False,"reason":str(exc)[:500]}


def develop(client, goal, seed, source, *, context="", intent=None, revision=None, cancelled=lambda:False):
    from .factor_contract import capability_text
    if len(str(goal)) > 120_000:
        raise ValueError("开发要求超过 120,000 字符，请缩短后重试。")
    if revision is not None and revision["goal"] != goal:
        raise ValueError("修订要求与冻结记录不一致。")
    scope=capability_text(source)+"\n"+str(context)[:4000]
    return run_worker(client, dict(goal=str(goal),seed=str(seed or "")[:2000],scope=scope,revision=revision,intent={"research_intent":goal, **(intent or {"hypothesis":goal})}), source, cancelled)


def run_worker(client, request, source, cancelled=lambda: False):
    from .llm_adapter import _extract_json
    local=ROOT.parent/"rd_agent_costeer/runtime"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    py=os.environ.get("CERTALPHA_COSTEER_PYTHON") or (str(local) if local.is_file() else sys.executable)
    from ._paths import RUNS_DIR
    workspace_runtime = os.name=="nt" and sys.version_info[:2]==(3,12) and local.is_file() and not os.environ.get("CERTALPHA_COSTEER_PYTHON")
    if workspace_runtime:
        # Use the workspace interpreter for workspace I/O. The dependency-only
        # runtime is the same CPython ABI and supplies the pinned Co-STEER stack.
        py=sys.executable
    from .repair_memory import assess, remember
    seen=set()
    hints=[]
    if request.get("mode")!="parent_selection":
        intent=request.get("intent") or {}
        hints=remember(RUNS_DIR,source,intent)
        if hints:
            request=dict(request,scope=request["scope"]+"\n已验证的同任务实现修复提示（不涉及业绩）"+
                         json.dumps(hints,ensure_ascii=False))
    scratch=Path(RUNS_DIR)/"costeer_tmp"
    # Upstream Loguru treats braces in pytest / sandbox paths as format tokens.
    if "{" in str(scratch) or "}" in str(scratch) or (os.name=="nt" and len(str(scratch))>135):
        scratch=ROOT/"certalpha_runs"/"costeer_tmp"
    scratch.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="w",dir=scratch) as tmp:
        env={k:v for k,v in os.environ.items() if k.upper() in {"PATH","SYSTEMROOT","WINDIR","TEMP","TMP","HOME","USERPROFILE","APPDATA","LOCALAPPDATA","SYSTEMDRIVE","COMSPEC","NUMBER_OF_PROCESSORS","PROCESSOR_ARCHITECTURE"}}
        if workspace_runtime:
            env["CERTALPHA_COSTEER_USE_PINNED_DEPS"] = "1"
        env.update(PYTHONUTF8="1",PYTHONIOENCODING="utf-8")
        with tempfile.TemporaryFile() as err:
            proc=subprocess.Popen([py,"-I",str(ROOT/"scripts/costeer_dsl_worker.py")],cwd=tmp,env=env,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding="utf8")
            lines=queue.Queue()
            def reader():
                try:
                    for line in proc.stdout:
                        lines.put(line)
                finally:
                    lines.put(None)
            threading.Thread(target=reader,daemon=True).start()
            def send(data):
                proc.stdin.write(json.dumps(data,ensure_ascii=True)+"\n")
                proc.stdin.flush()
            try:
                send(request)
                end=time.monotonic()+180
                while time.monotonic()<end:
                    if cancelled():
                        raise RuntimeError("Co-STEER 已取消")
                    try:
                        raw=lines.get(timeout=.25)
                    except queue.Empty:
                        continue
                    if raw is None:
                        err.seek(0)
                        raise RuntimeError("Co-STEER 未完成："+err.read().decode("utf8","replace")[-550:])
                    if not raw.startswith("{"):
                        continue
                    msg=json.loads(raw)
                    if msg["kind"]=="select" and request.get("mode")=="parent_selection":
                        from .parent_selection import parse_decision, INSTRUCTION
                        response = _extract_json(client.chat(msg["system"]+"\n"+INSTRUCTION,msg["prompt"]))
                        send(parse_decision(response, len(request["parents"])))
                    elif msg["kind"]=="validate":
                        check=validate(msg["expression"],source)
                        window = (request.get("revision") or {}).get("window")
                        if check["ok"] and window:
                            from .factor_revision import check_window
                            check.update(check_window(window, msg["expression"]))
                        if check["ok"]:
                            from .intent_probe import inspect_factor
                            probe=inspect_factor({**request.get("intent",{}),"expression":msg["expression"]},
                                                 window_edit_verified=bool(window))
                            if probe["window"] != "not_applicable" or probe["intent"] in ("reversal","momentum","lowvol","ambiguous","relative_volume","relative_amount"):
                                check["intent_probe"] = probe
                                if not window or not probe["allowed"]:
                                    check.update(ok=probe["allowed"], reason=probe["reason"])
                        send(assess(check,msg["expression"],seen))
                    elif msg["kind"]=="generate":
                        raw_reply=client.chat("你是 Co-STEER 因子实现器。只返回 JSON 对象，expression 是 CertAlpha DSL，不生成 Python。不更改研究假设。上游模板中的 code 对应表达式。",
                                              msg["context"])
                        answer=_extract_json(raw_reply)
                        expr=answer.get("expression") if isinstance(answer,dict) else None
                        if not isinstance(expr,str) or len(expr)>2000:
                            raise ValueError("Co-STEER 模型未返回有效 expression")
                        send({"expression":expr})
                    elif msg["kind"]=="result":
                        if proc.wait(timeout=10)!=0:
                            raise RuntimeError("Co-STEER 子进程异常退出")
                        if "attempts" in msg and request.get("mode")!="parent_selection":
                            remember(RUNS_DIR,source,intent,msg)
                            msg["repair_memory"]=hints
                            msg["stop_reason"]=("verified" if msg["accepted"] else
                                msg["attempts"][-1].get("stop","repair_budget"))
                        return dict(msg,data_source=source)
                raise TimeoutError("Co-STEER 超时")
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                proc.stdin.close()
                proc.stdout.close()
