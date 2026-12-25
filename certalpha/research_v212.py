"""Offline expansion of V2.10 with auditable economic hypotheses."""
from collections import Counter
from dataclasses import asdict
from random import Random

from .economic_hypotheses import HYPOTHESES
from .factor_repair import MechanismFormula
from .research_v210 import Diversity, POLICY as PRIOR_POLICY
from .research_v29 import phase
from .search_evidence_journal import digest

VERSION = "v2.12"
POLICY = dict(PRIOR_POLICY, mechanism_steps=[3,5], generator="rules",
              registry=digest({k:asdict(h) for k,h in HYPOTHESES.items()}))


def mechanism_id(formula):
    return formula.get("mechanism", "base_"+formula["family"])


class Mechanisms(Diversity):
    def __init__(self,tasks,budget):
        super().__init__(tasks,budget)
        self.tried = Counter()
        self.by_id = {}

    def allocation(self, task, n, parent, seen, diag, neutral, has_model):
        if has_model:
            raise ValueError("mechanism search is offline only")
        if phase(n) in POLICY["mechanism_steps"]:
            options = {}
            for key,h in HYPOTHESES.items():
                if h.family != parent.family:
                    continue
                f = MechanismFormula(**dict(asdict(parent),mechanism=key))
                if f not in seen:
                    options[key]=f
            if options:
                keys=sorted(options)
                Random(f"{task}/{n}/mechanism").shuffle(keys)
                keys.sort(key=lambda k:self.tried[k])
                keys=keys[:POLICY["shortlist"]]
                menu={"mechanism="+k:options[k] for k in keys}
                plans={"mechanism="+k:dict(id=k,anomaly=HYPOTHESES[k].name+"（待检验）",
                       evidence={},explanation=HYPOTHESES[k].prediction) for k in keys}
                return menu,plans,dict(model_request=False,ordered_edits=list(menu),
                    reserve_edit=next(iter(menu)),available=len(menu),plans_digest=digest(plans),
                    branch_step=n,prior_separated=self.counts()[task],mechanism=keys[0])
        menu,plans,meta=super().allocation(task,n,parent,seen,diag,neutral,False)
        return menu,plans,dict(meta,mechanism=getattr(parent,"mechanism",None))

    def observe(self, task, proposal, result):
        super().observe(task,proposal,result)
        if "formula" in proposal:
            key=mechanism_id(proposal["formula"])
            self.tried[key]+=1
            self.by_id[result["candidate_id"]]=key

    def stats(self):
        qualified=sorted(self.retained-self.unknown-self.neighbors)
        return dict(super().stats(),mechanism_counts=dict(self.tried),
                    mechanism_candidates={cid:self.by_id[cid] for cid in qualified},
                    mechanism_names={k:h.name for k,h in HYPOTHESES.items()})
