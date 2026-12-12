"""Private JSON-lines worker for the pinned upstream Co-STEER loop. No model credentials needed."""
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

SHA = "10adff7508d5be97c37faac0e0c23be3b142525bd34a2e893158f072286766db"


def ask(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields),ensure_ascii=True),flush=True)
    return json.loads(input())


def select_parent(req, llm_utils):
    # Upstream LLMSelect builds the task prompt and returns the winning task indices.
    from types import SimpleNamespace
    answer = {}
    class SchedulerBackend:
        def build_messages_and_calculate_token(self, **kw):
            return len(kw["system_prompt"] + kw["user_prompt"])
        def build_messages_and_create_chat_completion(self, **kw):
            answer.update(ask("select", system=kw["system_prompt"], prompt=kw["user_prompt"]))
            return json.dumps(answer)
    llm_utils.APIBackend = SchedulerBackend
    from rdagent.components.coder.factor_coder.CoSTEER.scheduler import LLMSelect
    from rdagent.components.coder.factor_coder.factor import FactorTask
    tasks = [FactorTask(c["run_id"], json.dumps(c, ensure_ascii=False), c["expression"]) for c in req["parents"]]
    # The upstream prompt includes a task only if it has a trace entry. An empty
    # trace explicitly means there has been no previous implementation attempt.
    trace = {t.get_task_information(): ([],) for t in tasks}
    scenario = SimpleNamespace(get_scenario_all_desc=lambda: req["scope"])
    selection = LLMSelect(list(range(len(tasks))), 1, SimpleNamespace(sub_tasks=tasks), trace, scenario)
    if "selected_factor" not in answer or selection != answer["selected_factor"]:
        raise ValueError("上游选择与模型回执不一致")
    print(json.dumps(dict(kind="result", engine="RD-Agent FactorCoSTEER.scheduler.LLMSelect",
                          version="0.3.0", wheelSha256=SHA, decision=answer)),flush=True)


def main():
    req=json.loads(input())
    if os.environ.get("CERTALPHA_COSTEER_USE_PINNED_DEPS") == "1":
        import site
        deps=Path(__file__).resolve().parents[2]/"rd_agent_costeer/runtime/Lib/site-packages"
        if deps.is_dir() and str(deps) not in sys.path:
            site.addsitedir(str(deps))
            sys.path.remove(str(deps))
            sys.path.insert(0,str(deps))
    wheel=Path(__file__).resolve().parents[1]/"external/costeer/rdagent-0.3.0-py3-none-any.whl"
    if hashlib.sha256(wheel.read_bytes()).hexdigest()!=SHA:
        raise ValueError("Co-STEER wheel SHA-256 mismatch")
    with zipfile.ZipFile(wheel) as z:
        z.extractall("upstream")
    sys.path.insert(0,str(Path("upstream").resolve()))
    from rdagent.oai import llm_utils
    if req.get("mode") == "parent_selection":
        return select_parent(req, llm_utils)
    attempts=[]

    class RepairStopped(Exception):
        """End the local search when another call cannot add evidence."""

    class DSLModel:
        def __init__(self,**kw): pass
        def build_chat_session(self,session_system_prompt,**kw):
            self.system=session_system_prompt
            return self
        def build_chat_completion_message_and_calculate_token(self,user_prompt,**kw):
            return len((self.system+user_prompt).encode())
        def build_chat_completion(self,user_prompt,**kw):
            if not attempts and req["seed"]:
                code=req["seed"]
            else:
                # Upstream prompts request a Python file under "code". That is
                # an internal representation. The provider implements a DSL only.
                prompt = json.dumps({
                    "当前任务":req["goal"], "数据合同与研究背景":req["scope"],
                    **({"单窗口修订":req["revision"]["window"]}
                       if (req.get("revision") or {}).get("window") else {}),
                    "开发反馈":[{"expression":a["expression"],"reason":a["reason"],"failure_type":a.get("failure_type"),
                              "repair_hint":a.get("repair_hint")} for a in attempts[-3:]],
                    "输出约定": '只返回 {"expression":"单行 CertAlpha DSL"}，字段必须叫 expression。不输出 Python、代码围栏或其他字段。'
                }, ensure_ascii=False)
                code=ask("generate",context=prompt)["expression"]
            return json.dumps({"code":code})
        def create_embedding(self,input_content,**kw):
            from sklearn.feature_extraction.text import HashingVectorizer
            single=isinstance(input_content,str)
            rows=HashingVectorizer(n_features=256,analyzer="char",ngram_range=(2,4)).transform(
                [input_content] if single else input_content).toarray().tolist()
            return rows[0] if single else rows

    llm_utils.APIBackend=DSLModel
    from rdagent.components.coder.factor_coder.CoSTEER import FactorCoSTEER
    from rdagent.components.coder.factor_coder.CoSTEER.evaluators import FactorMultiFeedback, FactorSingleFeedback
    from rdagent.components.coder.factor_coder.config import FACTOR_IMPLEMENT_SETTINGS as cfg
    from rdagent.components.coder.factor_coder.factor import FactorTask,FactorExperiment
    from rdagent.core.conf import RD_AGENT_SETTINGS
    # All paths are inside the parent's fresh temporary working directory.
    RD_AGENT_SETTINGS.multi_proc_n=1
    cfg.max_loop=3
    cfg.knowledge_base_path=cfg.new_knowledge_base_path=None
    cfg.select_method="scheduler"
    cfg.select_threshold=1
    class Scope:
        def get_scenario_all_desc(self,*a,**kw):
            return "CertAlpha factor DSL, return an expression only; no Python, files or backtests. "+req["scope"]
    class StaticEvaluator:
        def evaluate(self,evo,queried_knowledge):
            key=evo.sub_tasks[0].get_task_information()
            if key in queried_knowledge.success_task_to_knowledge_dict:
                return FactorMultiFeedback([queried_knowledge.success_task_to_knowledge_dict[key].feedback])
            expr=evo.sub_workspace_list[0].code_dict["factor.py"]
            check=ask("validate",expression=expr)
            attempts.append(dict(expression=expr,**check))
            if check.get("stop"):
                raise RepairStopped
            reference = check.get("intent_probe", {}).get("reference")
            numerical = bool(reference and reference["cases"])
            fb=FactorSingleFeedback(execution_feedback=check["reason"],value_generated_flag=numerical,
                code_feedback=check["reason"],factor_value_feedback=reference["reason"] if reference else "No numerical evaluation.",
                final_decision=check["ok"],final_feedback=check["reason"],final_decision_based_on_gt=numerical)
            return FactorMultiFeedback([fb])
    coder=FactorCoSTEER(scen=Scope(),filter_final_evo=False)
    coder.factor_evaluator=StaticEvaluator()
    task=FactorTask("candidate",req["goal"],req["seed"] or "Develop a DSL expression.")
    try:
        coder.develop(FactorExperiment(sub_tasks=[task]))
    except RepairStopped:
        pass
    print(json.dumps(dict(kind="result",engine="RD-Agent FactorCoSTEER",version="0.3.0",
        wheelSha256=SHA, attempts=attempts,accepted=bool(attempts and attempts[-1]["ok"]),
        expression=attempts[-1]["expression"], loops=len(coder.evolve_agent.evolving_trace),
        evaluation=("dsl_contract_ast_and_synthetic_reference" if any(
            a.get("intent_probe", {}).get("reference") for a in attempts) else "dsl_contract_and_ast_only"))),flush=True)

if __name__=="__main__":
    main()
