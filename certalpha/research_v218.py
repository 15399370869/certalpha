"""Fixed information expansion and development-only budget adaptation."""
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from random import Random

from .economic_hypotheses import Hypothesis, DAY, RET
from .factor_repair import MechanismFormula
from .research_v29 import phase
from .research_v210 import Diversity
from .research_v212 import Mechanisms
from .research_v215 import Falsifier, POLICY
from .search_evidence_journal import digest

FIXED, ADAPTIVE = VERSIONS = ("v2.17", "v2.18")


@dataclass(frozen=True)
class SourceHypothesis(Hypothesis):
    # Simpler rival fixed before observing outcomes. Apply the same outer edits.
    rival: str


SPAN = "((high-low)/close)"
PRESSURE = "((2*close-high-low)/(high-low+0.000001))"
CASH = "(amount/(ts_mean(amount,20)+1))"
REPORT = "rpt_cnt_3m"
NEW = {
    "source_flush": SourceHypothesis("reversal", "盘中探底回收",
        "ts_mean((close-low)/close,{w})", "若急售在日内得到承接，收盘脱离最低价越多，随后越容易修复。",
        f"ts_mean({DAY},{{w}})"),
    "source_rejection": SourceHypothesis("reversal", "尾盘卖压折价",
        f"-ts_mean({PRESSURE},{{w}})", "若日内卖单迫使价格接近当日低点，接近区间底部的股票随后应反弹。",
        f"-ts_mean({DAY},{{w}})"),
    "source_block": SourceHypothesis("reversal", "大额成交冲击修复",
        f"-ts_mean({RET}*{CASH},{{w}})", "若大额成交导致暂时偏离，按相对成交金额加权的跌幅应比按成交量加权更能识别修复。",
        f"-ts_mean({RET}*volume/(ts_mean(volume,20)+1),{{w}})"),
    "source_crowd": SourceHypothesis("reversal", "研报密集期过度反应",
        f"-ts_mean({RET}*{REPORT},{{w}})", "若密集传播放大短期悲观情绪，有更多报告伴随的下跌随后应恢复得更快。",
        f"-ts_mean({RET}+0*{REPORT},{{w}})"),
    "source_break": SourceHypothesis("trend", "突破盘中供给区",
        "close/ts_max(delay(high,1),{w})", "若前期盘中高点代表卖单供给，收盘穿越该价位后升势应持续。",
        "close/ts_max(delay(close,1),{w})"),
    "source_floor": SourceHypothesis("trend", "盘中支撑抬升",
        "ts_min(low,{w})/delay(ts_min(low,{w}),{w})", "若持续买盘抬高最低成交价，区间低点上移较快的股票应继续上涨。",
        "ts_min(close,{w})/delay(ts_min(close,{w}),{w})"),
    "source_flow": SourceHypothesis("trend", "资金方向持续",
        f"ts_sum(sign({RET})*amount,{{w}})/(ts_sum(amount,{{w}})+1)", "若资金方向延续，成交金额集中在上涨日的股票随后应相对走强。",
        f"ts_sum(sign({RET})*volume,{{w}})/(ts_sum(volume,{{w}})+1)"),
    "source_diffusion": SourceHypothesis("trend", "低研报覆盖下的慢反应",
        f"ts_mean({RET}/(1+{REPORT}),{{w}})", "若信息在低关注股票中传播较慢，低覆盖期形成的上涨应有更强延续性。",
        f"ts_mean({RET}+0*{REPORT},{{w}})"),
    "source_impact": SourceHypothesis("volume", "单位成交金额冲击",
        f"ts_mean(abs({RET})/(amount+1),{{w}})", "若流动性风险获得补偿，真实成交金额对应的价格冲击应比近似金额更有解释力。",
        f"ts_mean(abs({RET})/(volume*close+1),{{w}})"),
    "source_depth": SourceHypothesis("volume", "冲击吸收能力",
        f"-ts_mean({SPAN}/(amount+1),{{w}})", "若盘口深度缓冲抛单，单位资金引发的日内振幅较小的股票应占优。",
        f"-ts_mean({SPAN}/(volume*close+1),{{w}})"),
    "source_decay": SourceHypothesis("volume", "交易资金退潮",
        "-ts_mean(amount,{w})/(ts_mean(amount,40)+1)", "若投机资金退潮缓解卖压，近期金额相对长期水平下降的股票应修复。",
        "-ts_mean(volume,{w})/(ts_mean(volume,40)+1)"),
    "source_attention": SourceHypothesis("volume", "研报关注与交易背离",
        f"ts_mean({REPORT}/(1+{CASH}),{{w}})", "若研报关注尚未转化为成交需求，覆盖密集且成交相对冷清的股票应随后走强。",
        f"ts_mean({REPORT},{{w}})"),
    "source_range": SourceHypothesis("low_vol", "日内分歧",
        f"-ts_mean({SPAN},{{w}})", "若高低价差揭示收盘收益遗漏的分歧，平均振幅小的股票应更稳健。",
        f"-ts_mean(abs({RET}),{{w}})"),
    "source_tail": SourceHypothesis("low_vol", "盘中下行尾部",
        "-ts_max((open-low)/open,{w})", "若急跌压力会重现，近期从开盘至最低价的最大跌幅较小的股票应占优。",
        "-ts_max((open-close)/open,{w})"),
    "source_funding": SourceHypothesis("low_vol", "资金稳定性",
        "-ts_std(amount,{w})/(ts_mean(amount,{w})+1)", "若资金不稳预示流动性风险，成交金额变异较低的股票应占优。",
        "-ts_std(volume,{w})/(ts_mean(volume,{w})+1)"),
    "source_uncertainty": SourceHypothesis("low_vol", "信息覆盖下的异常分歧",
        f"-ts_mean({SPAN}*{REPORT},{{w}})", "若充分讨论后仍有大幅振荡意味着未解分歧，报告覆盖加权的振幅越小应越稳健。",
        f"-ts_mean({SPAN}+0*{REPORT},{{w}})"),
}
RULE = "扩展信息假说还须在加费与延迟情景下超过预先指定的简化解释。"
DESIGNS = {v:dict(POLICY, source_registry=digest({k:asdict(h) for k,h in NEW.items()}),
    source_step=2, publication_window="[T-90 calendar days,T)", adaptive=v==ADAPTIVE,
    pilot=4, retain_every=5, reward="unique separated development keeps then separated trials")
    for v in VERSIONS}


class Expander(Falsifier):
    def __init__(self, tasks, budget, version):
        super().__init__(tasks, budget)
        self.design = DESIGNS[version]
        self.routes = {}
        self.redirects = 0

    def ledger(self):
        separated = self.paths.keys() - self.neighbors - self.unknown
        trials = Counter(self.routes.values())
        distinct = Counter(self.routes[c] for c in separated)
        winners = {k: set() for k in trials}
        for cid in separated & self.retained:
            winners[self.routes[cid]].add(self.by_id[cid])
        return {k:dict(attempts=n, separated=distinct[k], mechanisms=len(winners[k]))
                for k,n in trials.items()}

    def route(self, n, ledger):
        step = phase(n)
        if step != 5:
            return {2:"source",3:"classic"}.get(step,"edit")
        pilot = self.design["pilot"]
        if not self.design["adaptive"] or n==5 or self.redirects % self.design["retain_every"] == self.design["retain_every"]-1:
            return "interaction"
        ready = {k:r for k,r in ledger.items() if r["attempts"]>=pilot}
        if "interaction" not in ready:
            return "interaction"
        def quality(k):
            r = ready[k]
            return (Fraction(r["mechanisms"],r["attempts"]),
                    Fraction(r["separated"],r["attempts"]), k=="interaction")
        return max(ready,key=quality)

    def source_menu(self, task, n, parent, seen):
        options = {k:MechanismFormula(**dict(asdict(parent),mechanism=k))
                   for k,h in NEW.items() if h.family==parent.family}
        keys = sorted(k for k,f in options.items() if f not in seen)
        if not keys:
            return None
        Random(f"{task}/{n}/source").shuffle(keys)
        keys.sort(key=lambda k:self.tried[k])
        keys = keys[:self.design["shortlist"]]
        menu = {"mechanism="+k:options[k] for k in keys}
        plans = {"mechanism="+k:dict(id=k,anomaly=NEW[k].name+"（待检验）",
                 evidence={},explanation=NEW[k].prediction) for k in keys}
        return menu,plans,dict(model_request=False, ordered_edits=list(menu),
            reserve_edit=next(iter(menu)), available=len(menu), plans_digest=digest(plans),
            branch_step=n, prior_separated=self.counts()[task], mechanism=keys[0])

    def allocation(self, task, n, parent, seen, diag, neutral, has_model):
        if has_model:
            raise ValueError("source searches are offline")
        ledger = self.ledger()
        route = self.route(n,ledger)
        args = task,n,parent,seen,diag,neutral,False
        selected = self.source_menu(task,n,parent,seen) if route=="source" else None
        if route=="classic" and phase(n)==5:
            selected = Mechanisms.allocation(self,*args)
        if route=="edit" and phase(n)==5:
            selected = Diversity.allocation(self,*args)
        if not selected or not selected[1]:
            selected = super().allocation(*args)
        menu,plans,meta = selected
        return menu,plans,dict(meta, routing=dict(requested=route, prior=ledger))

    def observe(self, task, proposal, result):
        super().observe(task,proposal,result)
        cid = result["candidate_id"]
        key = self.by_id.get(cid,"")
        route = "edit"
        if proposal.get("edit","").startswith("mechanism="):
            route = ("source" if key in NEW else "interaction" if key.startswith("interaction:") else "classic")
        self.routes[cid] = route
        if phase(self.spent[task])==5 and self.spent[task]>5:
            self.redirects += 1

    def stats(self):
        stats = super().stats()
        stats["mechanism_names"].update({k:h.name for k,h in NEW.items()})
        stats["routing"] = self.ledger()
        return stats
