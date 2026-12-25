from types import SimpleNamespace
import json
import pytest

from certalpha.route_benchmark_report import ROUTES, build_summary, encode, rebuild
from scripts.benchmark_routes import run_route


def meta(n):
    return dict(note="开发期", budget_per_route=n, llm_mode="test",
                profile="legacy_reproduction", generated_at="original-date")


def rows(route, flags):
    return [dict(factor_id=f"{ROUTES[route]}_{i:02}", expression=f"x{i}", pre_passed=flag,
                 status="needs_revision" if flag else "rejected")
            for i, flag in enumerate(flags)]


@pytest.mark.parametrize("left,right,relation,phrase", [
    (2,2,"eq","相同（各 2 个）"), (1,2,"lt","少 1 个"), (3,1,"gt","多 2 个")])
def test_both_directions_and_ties_with_nonzero_random(left, right, relation, phrase):
    d = {k:rows(k,[i<n for i in range(4)]) for k,n in
         (("template",left),("llm",right),("random_dsl",2))}
    d["random_dsl"][0].update(status="passed",mean_rankic=None)
    r=build_summary(encode(d),meta(4))
    assert [c["relation"] for c in r["comparisons"]] == [relation]*2
    assert phrase in r["conclusion"] and "随机 DSL 2/4" in r["conclusion"]
    assert "随机 DSL 1" in r["conclusion"] and "优于" not in r["conclusion"]
    assert r["stats"]["random_dsl"]["survivor_mean_ic"] is None


def test_proposal_errors_duplicates_and_failed_evaluation_keep_their_slots():
    def propose(i):
        if i == 0:
            raise RuntimeError("private provider error")
        return SimpleNamespace(expression="same")
    def evaluate(s):
        if s.factor_id=="llm_02":
            raise ValueError("private evaluation error")
        return dict(status="needs_revision", stages={"prescreen":{"passed":True}})
    attempts=run_route("llm",3,propose,evaluate)
    assert [r["factor_id"] for r in attempts]==["llm_00","llm_01","llm_02"]
    assert "private" not in str(attempts)
    d={k:rows(k,[False]*3) for k in ROUTES}
    d["llm"]=attempts
    r=build_summary(encode(d),meta(3))["stats"]["llm"]
    assert (r["n_attempts"],r["n_candidates"],r["generation_failed"],r["evaluation_failed"])==(3,2,1,1)
    assert (r["duplicate_attempts"],r["pre_screen_pass"],r["needs_revision"],r["passed"])==(1,1,1,0)
    assert r["pre_screen_rate"]==.333


def test_all_generation_failures():
    def fail(_): raise RuntimeError()
    d={k:run_route(k,2,fail,lambda _:pytest.fail("no evaluation expected")) for k in ROUTES}
    summary=build_summary(encode(d),meta(2))
    assert all(s["generation_failed"]==2 and s["pre_screen_rate"]==0
               and s["n_candidates"]==0 for s in summary["stats"].values())


def test_historical_shape_and_rebuild_is_read_only_on_details(tmp_path):
    d={k:rows(k,[i<n for i in range(30)]) for k,n in
       (("template",4),("llm",2),("random_dsl",0))}
    for i in (2,3):
        d["template"][i]["expression"]=d["template"][i-2]["expression"]
    raw=encode(d)
    (tmp_path/"benchmark_details.json").write_bytes(raw)
    p=tmp_path/"benchmark_summary.json"
    p.write_bytes(encode({**meta(30),"conclusion":"旧错误文本"}))
    r=rebuild(tmp_path)
    assert "多 2 条" in r["conclusion"] and "相同（各 2 个）" in r["conclusion"]
    assert r["generated_at"]=="original-date" and rebuild(tmp_path)==r
    assert (tmp_path/"benchmark_details.json").read_bytes()==raw
    assert json.loads(p.read_bytes())==r


@pytest.mark.parametrize("bad",["missing","duplicate_id","status","string_bool","missing_route"])
def test_incomplete_or_corrupt_detail_cannot_replace_existing_summary(tmp_path,bad):
    d={k:rows(k,[True,False]) for k in ROUTES}
    if bad=="missing": d["llm"].pop()
    if bad=="duplicate_id": d["llm"][1]["factor_id"]="llm_00"
    if bad=="status": d["llm"][0]["status"]="unknown"
    if bad=="string_bool": d["llm"][0]["pre_passed"]="false"
    if bad=="missing_route": del d["random_dsl"]
    s=encode(meta(2))
    (tmp_path/"benchmark_details.json").write_bytes(encode(d))
    (tmp_path/"benchmark_summary.json").write_bytes(s)
    with pytest.raises(ValueError): rebuild(tmp_path)
    assert (tmp_path/"benchmark_summary.json").read_bytes()==s

def test_main_records_provider_failure_and_renders_report_from_saved_rows(tmp_path, monkeypatch):
    import sys
    import pandas as pd
    from scripts import benchmark_routes as script
    from certalpha import llm_adapter
    close = pd.DataFrame({"A": [1.]})
    panel = pd.concat({"close": close}, axis=1)
    monkeypatch.setattr(script,"build_panel",lambda *_: SimpleNamespace(
        close=close, open_=close, panel=panel, codes=["A"]))
    monkeypatch.setattr(script,"build_fwd_returns",lambda *a,**kw:close)
    monkeypatch.setattr(script.tempfile,"mkdtemp",lambda **kw: str(tmp_path))
    monkeypatch.setattr(script,"Orchestrator",lambda cfg: SimpleNamespace(
        process=lambda *a:dict(status="needs_revision",stages={"prescreen":{"passed":True}})))
    def proposal(prior, *, seq, prior_candidates):
        if seq==2: raise TimeoutError()
        return SimpleNamespace(expression="rank(close)",params={})
    monkeypatch.setattr(llm_adapter,"OpenAICompatClient",lambda: object())
    monkeypatch.setattr(llm_adapter,"HypothesisAgent",lambda **kw:SimpleNamespace(propose=proposal))
    monkeypatch.setattr(script,"OUT_DIR",str(tmp_path))
    monkeypatch.setenv("CERTALPHA_API_KEY","fixture")
    monkeypatch.setattr(sys,"argv",["benchmark_routes.py","--budget","3","--llm-real"])
    script.main()
    saved=json.loads((tmp_path/"benchmark_summary.json").read_bytes())
    assert saved==rebuild(tmp_path)
    assert saved["stats"]["llm"]["pre_screen_rate"]==.667
    assert saved["stats"]["llm"]["duplicate_attempts"]==1
    assert "LLM 生成失败 1 次" in saved["conclusion"]
    assert "随机 DSL 3/3" in saved["conclusion"]
