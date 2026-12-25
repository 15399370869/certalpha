"""Read-only, localized answers grounded in published, content-addressed evidence."""
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"certalpha_runs"
PUBLIC=ROOT/"webapp-ui"/"dist"/"research-evidence"
TOKEN=re.compile(r"(?<![\w-])(?:llm_\d{2,}|rnd_\d{2,}|tpl_\d{2,}|f_\d{8}_\d{3}|(?:base|rag|feedback|both)-[1-4])(?![\w-])",re.ASCII|re.I)
def load(path):return json.loads(path.read_bytes())
def publish():
    from .route_benchmark_report import build_summary
    dests=[ROOT/"webapp-ui"/d/"research-evidence" for d in ("public","dist")]
    for dest in dests:dest.mkdir(parents=True,exist_ok=True)
    refs={}
    def put(key,raw):
        name=key+"-"+hashlib.sha256(raw).hexdigest()[:16]+".json"
        for dest in dests:
            p=dest/name
            if not p.exists():p.write_bytes(raw)
            if p.read_bytes()!=raw:raise ValueError("证据内容与编号不符")
        refs[key]=name
    route=RUNS/"route_benchmark"
    raw=(route/"benchmark_details.json").read_bytes()
    summary=load(route/"benchmark_summary.json")
    if summary!=build_summary(raw,summary):raise ValueError("摘要与明细不一致")
    put("route-details",raw);put("route-summary",(route/"benchmark_summary.json").read_bytes())
    # Extract just source records for the historic real-loop run, not entire directories.
    live=RUNS/"d3_agent_real"/"live_results.jsonl"
    reasons={r["factor_id"]:r for r in map(json.loads,(live.parent/"rejection_log.jsonl").read_bytes().splitlines())}
    for e in map(json.loads,live.read_bytes().splitlines()):
        fid=e.get("factor_id","")
        if not re.fullmatch(r"f_\d{8}_\d{3}",fid) or not e.get("record",{}).get("proposed"):continue
        rec=e["record"];pr=rec["proposed"]
        put(fid,json.dumps(dict(run="d3_agent_real",id=fid,hypothesis=pr.get("hypothesis"),expression=pr.get("expression"),
            state=rec.get("state"),status=rec.get("status"),rejection=reasons.get(fid),
            next_change=None,source="live_results.jsonl + rejection_log.jsonl",live_sha256=hashlib.sha256(live.read_bytes()).hexdigest()),
            ensure_ascii=False,indent=2).encode())
    trial=RUNS/"research_comparison_v1"/"factorial"
    if (trial/"results.json").exists():
        res=load(trial/"results.json");attempts=(trial/"attempts.json").read_bytes()
        if hashlib.sha256(attempts).hexdigest()!=res["attempts_sha256"]:raise ValueError("实验台账指纹错误")
        put("factorial-attempts",attempts);put("factorial-results",(trial/"results.json").read_bytes())
    for dest in dests:
        p=dest/"index.json"; tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(refs),encoding="utf8");tmp.replace(p)

def answer(text,history=(),*,origin="http://127.0.0.1:8600",public=PUBLIC):
    compare=bool(re.search(r"(AI|LLM|大模型).{0,10}模板|模板.{0,10}(AI|LLM|大模型)",text,re.I))
    why=bool(re.search(r"淘汰|被拒|没过|未通过|失败原因|失败环节",text))
    factorial=bool(re.search(r"四组.{0,12}(实验|对照|结果)|RAG.{0,12}反馈|反馈.{0,12}RAG",text,re.I))
    if not (compare or factorial or why and ("因子" in text or TOKEN.search(text))):return None
    if re.search(r"截至|截止|当时|as.of|20\d\d[-年/]\d",text,re.I):
        return "这些实验档案包含事后判定。历史时点问题请使用带日期过滤的研究查询。"
    try:
        refs=load(public/"index.json")
        def get(key):
            name=refs[key]
            if not re.fullmatch(re.escape(key)+r"-[a-f0-9]{16}\.json",name):raise ValueError("证据路径异常")
            raw=(public/name).read_bytes()
            if hashlib.sha256(raw).hexdigest()[:16]!=name[-21:-5]:raise ValueError("证据指纹不符")
            return json.loads(raw),f"{origin}/research-evidence/{name}"
        r,link=get("route-summary")
        details,dl=get("route-details")
        rid=refs["route-details"][:-5]
        previous=next((str(m.get("text","")) for m in reversed(history) if m.get("role")=="assistant"),"")
        if compare and ("四组" in text or ("这轮" in text and "research_comparison_v1" in previous)) and "三路线" not in text:
            if "factorial-results" in refs:
                _,fl=get("factorial-results")
                return f"四组实验 `research_comparison_v1` 没有规则模板对照，无法回答该实验中 AI 是否比模板好。[四组结果]({fl})。要查看另一次对照，可问“三路线实验 AI 比模板好吗？”"
            return "四组实验没有规则模板对照；三路线历史实验另有记录。"
        if factorial:
            if "factorial-results" not in refs:return "四组实验尚未发布完整记录，当前没有可核验的结果。"
            res,rl=get("factorial-results");log,al=get("factorial-attempts")
            arms=", ".join(f"{k} {res['actual_full'][k]}/{len(rows)}" for k,rows in log.items())
            msg=(f"实验编号 `research_comparison_v1`。各组完成统一回测的候选数/尝试数为 {arms}。"
                 "仅用 2022 年失败信息产生反馈，全部提案冻结后统一比较 2023 年，未使用最终封存区间。")
            if res["effects"] is None:msg+="至少一组未完成全部候选的评估，预登记的 RAG、反馈及交互效应不可估计。"
            else:msg+="描述性差值（百分点）为 "+", ".join(f"{k} {v*100:.2f}" for k,v in res["effects"].items())+"，不作显著性推断。"
            return msg+f" [结果]({rl}) · [逐轮记录]({al})"
        if compare:
            return (f"实验编号 `{rid}`（三路线历史开发实验，每路线尝试 {r['budget_per_route']} 次）。"
                    +r["conclusion"]+f"\n\n[实验摘要]({link}) · [逐候选明细]({dl})")
        ids=TOKEN.findall(text)
        if not ids and history:
            for msg in reversed(history):
                body=str(msg.get("text",""))
                if body==text:continue
                if msg.get("role")=="assistant":
                    ids=re.findall(r"候选 `("+TOKEN.pattern+r")`",body,flags=re.ASCII|re.I)
                elif msg.get("role")=="user":
                    ids=TOKEN.findall(body)
                if ids or msg.get("role")=="user":break
        if len(set(ids))!=1:
            return "请指定一个候选编号，例如 `f_20260901_001`。三路线对照与真实闭环是两个实验，不能根据“这个因子”猜测对象。"
        fid=ids[0].lower()
        if fid.startswith("f_") and fid in refs:
            rec,url=get(fid);rr=rec.get("rejection") or {}
            return (f"实验 `d3_agent_real`，候选 `{fid}`。\n\n假设：{rec['hypothesis']}\n\n公式：`{rec['expression']}`"
                f"\n\n记录状态：{rec['status']}。环节：{rr.get('reason_code') or rec['state']}。依据：{rr.get('detail') or '未记录'}。"
                f"\n\n下一轮改动：历史账本没有绑定该候选的后继，不能把后续提案写成已执行修复。[原始判定摘录]({url})")
        for arm,rows in details.items():
            rec=next((x for x in rows if x["factor_id"]==fid),None)
            if rec:
                return (f"实验 `{rid}`，候选 `{fid}`。公式 `{rec['expression']}`，最终状态 `{rec['status']}`，"
                    f"通过预筛：{rec['pre_passed']}，预筛 RankIC：{rec.get('mean_rankic')}。"
                    f"此明细未保存完整假设、具体淘汰原因或下一轮改动。[逐候选明细]({dl})")
        if "factorial-attempts" in refs:
            log,url=get("factorial-attempts")
            for arm,rows in log.items():
                for i,row in enumerate(rows):
                    if row["id"]!=fid:continue
                    nxt=rows[i+1] if i+1<len(rows) else None
                    linked=nxt and any(e["id"]==fid for e in nxt["request"]["failures"])
                    change=f"{nxt['id']} 收到了该条反馈；下一轮实际参数 {nxt.get('terms')}，模型自述 {nxt.get('change') or '未提供'}" if linked else "没有记录到下一轮使用这条反馈。"
                    return (f"实验 `research_comparison_v1`，候选 `{fid}`。假设：{row.get('hypothesis') or '未生成'}。"
                        f"公式参数（因子、窗口、方向，截面排名等权）：`{row.get('terms')}`。状态 {row['status']}。"
                        f"环节：{row.get('failure_stage') or '通过开发门槛'}；依据：{row.get('failure_reason') or '见开发期结果'}。"
                        f"下一轮改动：{change}。[提案与反馈明细]({url})")
        return f"已核验的实验档案中没有候选 `{fid}`。[三路线明细]({dl})"
    except (KeyError,TypeError,ValueError,OSError):
        return "实验原始证据暂不可用或指纹不匹配，本次无法给出可核查的判断。"


def handle_turn(manager,sess,message,origin,ts):
    if sess.get("pit_as_of") is not None or sess.get("attachments") or sess.get("strategy_task"):
        return False
    reply=answer(message,sess["messages"],origin=origin)
    if reply is None:return False
    with manager.lock:
        record={"role":"assistant","text":reply,"ts":ts,"model":"实验档案"}
        if hasattr(manager,"_append_message"):manager._append_message(sess,record)
        else:sess["messages"].append(record)
        sess["status"]="done"
        manager._persist_locked(sess)
    return True
