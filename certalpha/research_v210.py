"""Prospective diversification from completed development trials only."""
from collections import Counter
from fractions import Fraction

from .research_contract import GATE
from .search_evidence_journal import digest
from . import research_v29 as prior

VERSION = "v2.10"
POLICY = dict(prior.POLICY, redistribution=True, block=5, similarity_pct=90,
              max_shift=5, shortlist=4, signal="completed_development_target_portfolios")


def validate(tasks, budget):
    if budget not in (10, 15, 20, 25) or not tasks or len(tasks)*budget > 160:
        raise ValueError("diversification requires 10, 15, 20 or 25 steps and at most 160 total")
    if any(not t.endswith("-E") for t in tasks) or len(tasks)!=len(set(tasks)):
        raise ValueError("invalid diversification tasks")


def overlap(a, b, scheduled):
    """Compare actual target sets on sufficiently many common dates, not their row positions."""
    common = a.keys() & b.keys()
    if len(common) < max(GATE.min_pairs, scheduled*GATE.min_coverage):
        return None
    return Fraction(sum(len(a[d] & b[d]) for d in common), 20*len(common))


class Diversity:
    def __init__(self, tasks, budget, redistribute=True):
        validate(tasks,budget)
        self.tasks = list(tasks)
        self.budget = budget
        self.redistribute = redistribute
        self.floor = budget-5 if redistribute else budget
        self.spent = Counter()
        self.paths = {}
        self.neighbors = set()
        self.retained = set()
        self.unknown = set()
        self.closest = {}
        self.fields = {}
        self.calendar = None
        self.block_task = None
        self.transfers = []

    def counts(self):
        return Counter(cid.split("/")[0] for cid in self.paths
                       if cid not in self.neighbors and cid not in self.unknown)

    def block_rank(self, task, distinct):
        return (Fraction(distinct[task],self.spent[task]), -self.spent[task])

    def next_task(self, parents, seen, neutral):
        total = sum(self.spent.values())
        if total >= len(self.tasks)*self.budget:
            raise ValueError("diversification budget already spent")
        if total < len(self.tasks)*self.floor:
            return self.tasks[total % len(self.tasks)]
        if total % 5 == 0:
            distinct = self.counts()
            available = [t for t in self.tasks if self.spent[t] < self.budget+5]
            # Favor a full block with fresh edits, then the share with no close neighbor.
            def rank(t):
                room = sum(child not in seen for _,child in parents[t].children(neutral))
                return (min(room,5),*self.block_rank(t,distinct))
            self.block_task = max(available,key=rank)
            self.transfers.append(dict(after=total, task=self.block_task, spent=self.spent[self.block_task],
                                       separated=distinct[self.block_task]))
        return self.block_task

    def observe(self, task, proposal, result):
        self.spent[task] += 1
        if result["status"]!="EVALUATED" or result["decision"]["status"]=="insufficient":
            return
        cid = result["candidate_id"]
        dates = result["schedule"]
        if self.calendar is None:
            self.calendar = dates
        if self.calendar!=dates:
            raise ValueError("development calendar mismatch")
        path = {d:frozenset(names) for d,names in result["targets"].items()}
        if not set(path)<=set(dates) or any(len(s)!=20 for s in path.values()):
            raise ValueError("invalid Top20 targets")
        if len(path)<max(GATE.min_pairs,len(dates)*GATE.min_coverage):
            self.unknown.add(cid)
        self.fields[cid]=proposal["edit"].split("=")[0]
        for peer,old in self.paths.items():
            value=overlap(path,old,len(dates))
            if value is None:
                self.unknown.update((cid,peer))
                continue
            if value*100>=POLICY["similarity_pct"]:
                self.neighbors.update((cid,peer))
            for own,other in ((cid,peer),(peer,cid)):
                if own not in self.closest or value>self.closest[own][0]:
                    self.closest[own]=(value,other)
        self.paths[cid]=path
        if result["decision"]["status"] == "keep":
            self.retained.add(cid)

    def stats(self):
        return dict(separated=sum(self.counts().values()), close=len(self.neighbors),
                    retained_separated=len(self.retained-self.neighbors-self.unknown),
                    unknown=len(self.unknown-self.neighbors), allocations=dict(self.spent),
                    separated_by_task=dict(self.counts()), blocks=self.transfers,
                    nearest={cid:dict(peer=other,overlap=float(rate))
                             for cid,(rate,other) in self.closest.items()})

    def allocation(self, task, n, parent, seen, diag, neutral, has_model):
        menu,plans,backup=prior.prepare(task,n,parent,seen,diag,neutral)
        # Avoid concentrating modifications around the same lookback or edit category.
        family=parent.family
        tried=[f.window for f in seen if f.family==family]
        prefix=family+"-"
        used=Counter(field for k,field in self.fields.items() if k.startswith(prefix))
        close=Counter(field for k,field in self.fields.items()
                      if k.startswith(prefix) and k in self.neighbors)
        def rank(k):
            field=k.split("=")[0]
            gap=min(abs(menu[k].window-w) for w in tried) if field=="window" else 0
            return (Fraction(close[field],max(1,used[field])), plans[k]["id"]=="explore",
                    used[field],-gap,k!=backup)
        keys=sorted(plans,key=rank)[:POLICY["shortlist"]]
        plans={k:plans[k] for k in keys}
        call=has_model and prior.phase(n) not in POLICY["local_steps"] and len(plans)>1
        return menu,plans,dict(model_request=call,ordered_edits=keys,reserve_edit=keys[0] if keys else None,
                               available=len(keys),plans_digest=digest(plans),
                               branch_step=self.spent[task]+1,prior_separated=self.counts()[task],
                               high_overlap_by_field=dict(close))
