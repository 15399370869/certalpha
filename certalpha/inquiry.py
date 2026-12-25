"""One question per run. Persist evidence and precommitments before seeing later dates."""
import json
import os

from .autoresearch_trace import attach_receipts
from .inquiry_design import (
    DESIGN, FOLLOW, MEASUREMENT, DISCOVERY, PRIMARY, REVIEW, RULES, FAMILY, STATES, Halt, decision,
    coverage, discover, intervention, measure, normalized, topic, warrants_control,
)
from .factor_repair import Formula
from .search_evidence_journal import SearchEvidenceJournal, digest, inspect_journal

PREFIX = "autoresearch_v2_topic_"
VERSION = "inquiry/v1"


def validate(body, provider):
    if (set(body) != {"mode", "family", "question", "provider"} or body["mode"] != "inquiry"
            or not isinstance(body["family"], str) or body["family"] not in FAMILY):
        raise ValueError("一次只接受一个方向和一个问题，不允许参数、批次或随机种子")
    if not provider or provider["fingerprint"] != body["provider"]:
        raise ValueError("需要工作台当前启用的 AI 模型，无法用离线搜索代替")
    return dict(family=body["family"], question=topic(body["question"]),
                provider=provider["fingerprint"], model=provider["model"])


def reserve(root, key, run_id):
    registry = root / "inquiry_reservations"
    registry.mkdir(exist_ok=True)
    path = registry / (digest(key) + ".json")
    try:
        with path.open("x", encoding="utf8") as f:
            json.dump({"run": run_id, "key": key}, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError:
        previous = json.loads(path.read_bytes())["run"]
        raise Halt("相同课题或实验已经登记，停止重复执行。原记录 " + previous) from None


def trial_id(family, plan):
    # Paraphrasing, swapping a rival, changing weights or asking for the other direction
    # cannot justify a second measurement on the same development period.
    return dict(family=family, state=plan["evidence"], dates=PRIMARY, outcome="rank_ic_gap_5d")


def ask(out, journal, campaign, name, system, data):
    public = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)
    journal.append("REQUEST", dict(step=name, input_hash=digest([system, public])))
    rows = {name: {"trace": {"requested": True}}}
    try:
        client = campaign.for_candidate(name)
        answer = client.chat(system, public)
    except Exception:
        raise Halt("模型调用失败，保留本次证据，不改用离线规则") from None
    finally:
        attach_receipts(out, {"model_task":campaign.task}, rows)
        receipt = rows[name]["trace"].get("receipt", {"state":"missing"})
        journal.append("RECEIPT", dict(step=name, **receipt))
    if receipt["state"] != "matched" or client.last_model != client.model:
        raise Halt("未获得可核对的同一模型回执，已停止")
    return answer


def registration(family, plan, facts):
    return dict(**plan, source=digest(facts), trial=trial_id(family, plan),
                expected="较强组减较弱组的五日 RankIC 在前后半段都应为正",
                stronger=facts[plan["evidence"]]["label"]+("高组" if plan["direction"]=="high" else "低组"),
                control=facts[plan["rival"]]["label"], baseline=Formula(family).code()["expression"],
                weight=STATES[plan["evidence"]][1], complement=plan["direction"]=="low",
                formula_hash=intervention(family, plan).identity, rules_hash=digest(RULES))


def conduct(out, journal, request, load, campaign, *, solicit=ask):
    def check():
        if (out / "cancel.request").exists():
            raise Halt("用户停止研究")
    def sample(dates):
        check()
        part = load(dates)
        if [str(x.date()) for x in (part.start, part.end)] != dates:
            raise Halt("实际数据区间与预登记区间不符")
        return part

    family, question = request["family"], request["question"]
    previous = clarification_source(out, request)
    if previous:
        source = previous["events"]
        facts = next(e["data"]["observations"] for e in source if e["kind"] == "EVIDENCE")
        journal.append("CLARIFY", dict(previous=previous["id"], tail=source[-1]["hash"],
            reason="沿用首次发现期观测，明确基线信号、未来收益与分组变量的区别。只补充一次说明，本次仅调用一次模型。"))
    else:
        journal.append("OBSERVE", {"period":DISCOVERY})
        discovery = sample(DISCOVERY)
        facts = discover(discovery, family)
    available = coverage(discovery, family) if not previous and len(facts)>=2 else []
    journal.append("EVIDENCE", {"observations":facts, "coverage":available})
    if len(facts) < 2:
        raise Halt("没有足够的同期观测支持两种可区分的解释")
    check()
    context = dict(topic=question, baseline=Formula(family).code()["expression"], family=FAMILY[family],
                   discovery=DISCOVERY, observations=facts, coverage=available, target=MEASUREMENT, protocol=RULES)
    plan = decision(solicit(out, journal, campaign, "design", DESIGN, context), facts)
    check()
    if available:
        pair = next(x for x in available if {x["first"],x["second"]} == {plan["evidence"],plan["rival"]})
        if pair["eligible"] < .8 * pair["days"]:
            raise Halt("发现期内，竞争变量分层后共同样本不足，未启动实验")
    record = registration(family, plan, facts)
    reserve(out.parent, record["trial"], out.name)
    journal.append("REGISTER", record)
    check()
    dev = sample(PRIMARY)
    main = measure(dev, family, plan)
    journal.append("PRIMARY", main)
    check()
    follow = False
    if warrants_control(main):
        evidence = dict(M1=main["effect"], M2=main["imbalance"])
        if previous:
            reply = dict(evidence="M2", reason="新观察满足已登记的混杂条件，按原设计执行分层对照。" + plan["distinguish"])
        else:
            prompt = dict(design=plan, new_observations=evidence, rule=RULES["control"])
            reply = decision(solicit(out, journal, campaign, "review", FOLLOW, prompt), facts, follow=True)
        check()
        journal.append("CONTROL_PLAN", dict(**reply, observation_hash=digest(evidence)))
        journal.append("CONTROL", measure(dev, family, plan, control=True))
        follow = True
    else:
        why = ("主实验方向没有稳定复现，不换参数重试" if main["effect"]["status"] != "supports"
               else "没有达到预先规定的混杂证据门槛，不再增加实验")
        journal.append("NO_CONTROL", {"reason":why})
    check()
    journal.append("LOCK", {"plan_hash":digest(record), "control":follow})
    old = sample(REVIEW)
    review = measure(old, family, plan)
    if follow:
        check()
        review["control"] = measure(old, family, plan, control=True)
    check()
    journal.append("HISTORY", review)
    journal.append("END", {"reason":"已按原方案复核。历史复核数据不反馈给模型，到此结束。"})


def execute_study(out, request, binding, load, model):
    info = dict(schema=VERSION, question=request["question"], family=request["family"],
                model=request["model"], discovery=DISCOVERY, primary=PRIMARY, history=REVIEW,
                measurement=MEASUREMENT, rules=RULES, **binding)
    journal = SearchEvidenceJournal(out / "events.jsonl", binding=info)
    try:
        campaign = model()
        conduct(out, journal, request, load, campaign)
    except Halt as exc:
        journal.append("HALT", dict(reason=str(exc)))
    except Exception as exc:
        journal.append("ERROR", dict(reason="数据、模型配置或执行异常，未给出研究结论", error=type(exc).__name__))
        raise
    finally:
        journal.close()
        proof = inspect_journal(journal.path)
        with (out/"summary.json").open("x", encoding="utf8") as f:
            json.dump({"tail":proof["tail_sha256"]}, f)


def view(out, active):
    path = out / "events.jsonl"
    summary = out / "summary.json"
    rows = []
    tail = "0"*64
    if path.exists():
        with path.open("rb") as f:
            for line in f:
                if active and not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                current = row.pop("sha256")
                if (row["sequence"] != len(rows) or row["previous"] != tail or digest(row) != current):
                    raise ValueError("课题账本校验失败")
                tail = current
                rows.append(dict(kind=row["kind"], at=row["at_utc"], data=row["payload"], hash=tail))
    finished = summary.exists() and not active
    if finished and (json.loads(summary.read_bytes())["tail"] != tail or not rows
                     or rows[-1]["kind"] not in {"END", "HALT", "ERROR"}):
        raise ValueError("课题结束记录与账本不符")
    state = ("running" if active else "unconfirmed" if not finished else
             {"END":"done", "HALT":"stopped", "ERROR":"failed"}[rows[-1]["kind"]])
    result = dict(id=out.name, state=state, verified=finished, events=rows)
    extra = out / "coverage_check.json"
    if finished and extra.exists():
        check = json.loads(extra.read_bytes())
        if (check["hash"] != digest(check["record"]) or check["record"]["tail"] != tail
                or check["record"]["files"] != digest(rows[0]["data"]["files"])):
            raise ValueError("分层核对与原记录不符")
        result["coverage_check"] = check["record"]
    return result


def clarification_source(out, request):
    """An older, pre-registration stop can be clarified once, using its exact discovery data."""
    if not (out / "events.jsonl").exists():
        return None
    current = view(out, True)["events"][0]["data"]
    for path in out.parent.glob(PREFIX + "*/question.json"):
        if path.parent == out or json.loads(path.read_bytes()) != request:
            continue
        result = view(path.parent, False)
        events = result["events"]
        if (not result["verified"] or [e["kind"] for e in events] !=
                ["RUN", "OBSERVE", "EVIDENCE", "REQUEST", "RECEIPT", "HALT"]):
            continue
        prior = events[0]["data"]
        if (prior.get("measurement") is None and events[-2]["data"].get("state") == "matched"
                and events[-1]["data"]["reason"].startswith("AI 建议停止")
                and current.get("files") and all(current[k] == prior[k] for k in
                    ("files", "discovery", "family", "question", "primary", "history", "rules"))):
            reserve(out.parent, {"clarify":result["id"]}, out.name)
            return result
        if not prior.get("measurement") and events[-1]["data"]["reason"].startswith("AI 建议停止"):
            raise Halt("原始研究条件发生变化，禁止继续")
    return None


def duplicate_question(root, request):
    key = normalized(request["question"])
    for path in root.glob(PREFIX + "*/question.json"):
        old = json.loads(path.read_bytes())
        if (old["family"] == request["family"] and normalized(old["question"]) == key
                and (path.parent / "events.jsonl").exists()):
            result = view(path.parent, False)
            if (any(e["kind"] in {"REGISTER", "CLARIFY"} for e in result["events"])
                    or (result["state"] == "stopped" and result["events"][0]["data"].get("measurement")
                        and any(e["kind"]=="RECEIPT" and e["data"].get("state")=="matched"
                                for e in result["events"]))):
                return path.parent.name
    return None
