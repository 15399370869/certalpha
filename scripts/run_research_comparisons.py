"""Run the registered CertAlpha development studies. Run stages separately; no implicit model calls."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from certalpha import research_comparison_v1 as c
from certalpha import joint_development as j
from certalpha.chat_experiment_evidence import publish


def audit():
    out=c.OUT
    t=out/"factorial"
    protocol=c.read(t/"protocol.json")
    log=c.read(t/"attempts.json")
    res=c.read(t/"results.json")
    def require(ok,msg):
        if not ok:raise ValueError(msg)
    require(protocol["panel"]["sha256"]==c.digest(out/"panel.parquet"),"行情指纹")
    require(protocol["protocol"]["final_holdout_used"] is False,"封存边界")
    require(res["attempts_sha256"]==c.digest(t/"attempts.json") and
            res["protocol_sha256"]==c.digest(t/"protocol.json"),"实验绑定")
    for arm,rows in log.items():
        require(len(rows)==c.BUDGET,"尝试预算")
        for i,r in enumerate(rows):
            require(r["request"]==c.context(arm,i+1,protocol["reports"],rows[:i]),"干预串组或反馈越界")
            require(r["id"]==f"{arm}-{i+1}","编号")
            test=res["evaluations"][arm][i]
            require((test is None)==(r["terms"] is None),"缺项核账")
            if test:
                require(r["model"]==c.MODEL and r["development"]["end"]<test["start"]
                        and test["end"]<"2024","模型或比较切分")
        require(res["actual_full"][arm]==sum(r["terms"] is not None for r in rows),"回测预算")
    joint=out/"joint"
    jp=c.read(joint/"protocol.json");s=c.read(joint/"selection.json");r=c.read(joint/"results.json")
    design=c.read(out/"joint_design.json") if (out/"joint_design.json").exists() else None
    if design:
        require(design["code_sha256"]==jp["code_sha256"] and design["grid"]==jp["grid"]
                and design["sets"]==jp["feature_sets"] and design["models"]==jp["models"],"预登记联合设计不符")
    require(jp["data_sha256"]==protocol["panel"]["sha256"],"数据不一致")
    require(r["selection_sha256"]==c.digest(joint/"selection.json") and
            r["protocol_sha256"]==c.digest(joint/"protocol.json"),"冻结选择绑定")
    for arm,grid in j.GRIDS.items():
        trials=s["trials"][arm]
        require([(v["feature_set"],v["model"]) for v in trials]==grid,"联合比较设计")
        win=trials[s["selected"][arm]]
        require(win["development"]["net_return"]==max(v["development"]["net_return"] for v in trials),"选择规则")
        require((r["results"][arm]["feature_set"],r["results"][arm]["model"])==(win["feature_set"],win["model"]),"选择后更换配置")
    print("四组尝试、反馈隔离、数据指纹、三阶段预算和选中配置均通过核账。")


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=["prepare","factorial","publish","joint","audit","report"])
    stage=a.parse_args().stage
    if stage=="prepare":
        c.OUT.mkdir(exist_ok=True);c.prepare(c.OUT)
    elif stage=="factorial":c.experiment(c.OUT)
    elif stage=="publish":publish()
    elif stage=="joint":j.run()
    elif stage=="report":
        from certalpha.comparison_report import render
        render(c.OUT)
    else:audit()
