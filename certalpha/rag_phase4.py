"""Freeze, generate and verify a local constrained development pilot. No online clients."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import factor_choices as fc
from .rag_trial import ROOT as PREVIOUS, MODEL_DIR, TASKS, fingerprint, rc, save
from .rag_trial_diagnostic import replay
from .rag_trial_report import inspect

ROOT = rc.ROOT/"certalpha_runs/rag_phase4"


def design():
    previous, diagnostic = replay(PREVIOUS)
    past = rc.read(rc.OUT/"factorial/attempts.json")
    history = {"v1/"+r["id"]:r["terms"] for arm in past.values() for r in arm if r["terms"]}
    history.update({"v3/"+r["id"]:r["terms"] for r in diagnostic if r["stage"]=="eligible"})
    slots = []
    # No prior choices from other arms, no outcome-dependent ordering or filtering.
    for original in previous["slots"]:
        i = TASKS.index(original["request"]["task"])
        slot = dict(original,topic=i,**fc.options(i,history))
        if not slot["choices"]:
            raise ValueError("没有合规候选")
        slots.append(slot)
    return dict(schema="rag-factor-pilot/v4",model=previous["model"],weights=previous["weights"],
                system=fc.SYSTEM,slots=slots,seed=42,greedy=True,thinking=False,max_tokens=2,
                retries=0,feedback=False,final_holdout_used=False,year=2023,distance=.2,
                publication_proxy=True,custody_pit=False,previous_plan=fingerprint(previous),
                previous_calls=rc.digest(PREVIOUS/"calls_seal.json"),panel=previous["data_sha256"],
                old_attempts=rc.digest(rc.OUT/"factorial/attempts.json"),
                primary="distinct backtestable complete registered formulas / 4",
                metrics=["pairwise ranks","top30","closing weights","dual neutral rankic h5","net"],
                legacy_diagnostic=[dict(id=r["id"],stage=r["stage"],contract=r["contract"]) for r in diagnostic],
                code={k:rc.digest(Path(__file__).with_name(k+".py")) for k in (
                    "factor_choices","rag_phase4","rag_trial_report","rag_trial_diagnostic",
                    "comparison_diversity","comparison_style_horizon","style_exposures","neutralize","industry_pit")})


def allowed(slot, prefix):
    if not prefix:
        return [*slot["choices"],"X"]
    if prefix=="X":
        return ["0"]
    if prefix not in slot["choices"]:
        raise ValueError("无效前缀")
    return ["0"]+[r["id"][1:] for r in slot["request"]["reports"]]


def generate(root,plan):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(6)
    torch.manual_seed(plan["seed"])
    tok = AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True,trust_remote_code=False,padding_side="left")
    ids = {}
    for ch in "ABCDEFGHX012":
        tokens = tok.encode(ch,add_special_tokens=False)
        if len(tokens)!=1 or tok.decode(tokens)!=ch:
            raise ValueError("模型词表与约束不兼容")
        ids[ch] = tokens[0]
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR,local_files_only=True,
        use_safetensors=True,trust_remote_code=False,dtype=torch.float32).eval()
    prompts = [tok.apply_chat_template([dict(role="system",content=plan["system"]),
        dict(role="user",content=fc.prompt(s))],add_generation_prompt=True,tokenize=False,
        enable_thinking=False) for s in plan["slots"]]
    batch = tok(prompts,padding=True,add_special_tokens=False,return_tensors="pt")
    width = batch.input_ids.shape[1]
    def constraint(index,tokens):
        prefix = tok.decode(tokens[width:].tolist())
        return [ids[c] for c in allowed(plan["slots"][index],prefix)]
    calls = root/"calls"
    calls.mkdir()
    for slot in plan["slots"]:
        save(calls/(slot["id"]+".reserved"),dict(plan=fingerprint(plan),slot=fingerprint(slot)))
    print("reserved",len(prompts),width,flush=True)
    try:
        with torch.inference_mode():
            outputs = model.generate(**batch,do_sample=False,max_new_tokens=2,
                temperature=None,top_p=None,top_k=None,pad_token_id=tok.pad_token_id,
                prefix_allowed_tokens_fn=constraint)
    except Exception as exc:
        save(root/"batch_failure.json",dict(error=type(exc).__name__,attempts=len(prompts)))
        raise
    for slot,seq,mask in zip(plan["slots"],outputs[:,width:],batch.attention_mask,strict=True):
        code = tok.decode(seq.tolist())
        row = dict(id=slot["id"],code=code,tokens=seq.tolist(),
                   usage=dict(prompt_tokens=int(mask.sum()),completion_tokens=len(seq),total_tokens=int(mask.sum())+len(seq)))
        save(calls/(slot["id"]+".json"),row)
        print(slot["id"],code,flush=True)
    save(root/"seal.json",{f.name:rc.digest(f) for f in calls.iterdir()})


def validate(plan,root):
    seal = rc.read(root/"seal.json")
    calls = root/"calls"
    expected = {s["id"]+suffix for s in plan["slots"] for suffix in (".json",".reserved")}
    if set(seal)!=expected or {p.name:rc.digest(p) for p in calls.iterdir()}!=seal:
        raise ValueError("响应不完整或被替换")
    rows = []
    for slot in plan["slots"]:
        base = calls/slot["id"]
        if rc.read(base.with_suffix(".reserved"))!=dict(plan=fingerprint(plan),slot=fingerprint(slot)):
            raise ValueError("调用记录不符")
        call = rc.read(base.with_suffix(".json"))
        if slot["id"]!=call["id"]:
            raise ValueError("提案编号错位")
        code = call["code"]
        try:
            proposal = fc.resolve(slot,code)
            stage = "response" if proposal else "abstained"
            raw = json.dumps(proposal,ensure_ascii=False)
            if proposal:
                fc.check(slot,code,raw)
        except (ValueError,TypeError,KeyError):
            stage,raw = "choice_invalid",""
        row = inspect(slot,dict(call,stage=stage,response=raw))
        if row["stage"]=="eligible" and not row["contract"]:
            row["stage"]="contract_failed"
        row.update(code=code)
        if row["stage"]=="eligible":
            option = slot["choices"][code[0]]
            row.update(expression=option["expression"],mechanism=option["mechanism"],
                       similar=option["similar"],predictions=option["predictions"])
        rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","generate","audit"])
    args=parser.parse_args()
    plan=design()
    if args.stage=="prepare":
        ROOT.mkdir()
        save(ROOT/"plan.json",plan)
        print(fingerprint(plan),[(s["id"],len(s["choices"])) for s in plan["slots"]])
    else:
        if plan!=rc.read(ROOT/"plan.json"):
            raise ValueError("输入或代码有变化，禁止继续")
        if args.stage=="generate":
            generate(ROOT,plan)
        else:
            print([(r["id"],r["stage"]) for r in validate(plan,ROOT)])


if __name__=="__main__":
    main()
