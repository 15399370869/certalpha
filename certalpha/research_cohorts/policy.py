"""Only completed development observations may determine the next economic hypothesis."""
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
from random import Random

from . import DEVELOPMENT,FAMILIES,VERSIONS
from .hypotheses import Idea,WINDOWS,EVENT_WINDOWS,EVENTS,PRIORITY,REPAIR,REASONS,drivers


def evidence(trial):
    """Use one cross-stock counterexample. Unavailable evidence alone cannot trigger repair."""
    options=[]
    for row in trial["rows"]:
        d=row["decision"]
        if d["status"]!="discard" or d["reason"]=="duplicate":
            continue
        flags=set(row["diagnosis"]["flags"])
        if d["reason"]=="component":
            flags.add("component")
        for reason in PRIORITY:
            if reason in flags:
                options.append((PRIORITY.index(reason),row["bucket"],reason,d["reason"]))
                break
    if not options:
        return None
    _,bucket,cause,gate=min(options)
    return dict(source=trial["candidate_id"],stock_group=bucket,cause=cause,
                observation=REASONS[cause],failed_gate=gate,
                original=trial["idea"]["mechanism"],driver=trial["idea"]["spec"]["driver"])


def reward(rows,multiple):
    if tuple(x["bucket"] for x in rows)!=DEVELOPMENT:
        raise ValueError("reward requires exact development cohorts")
    statuses=[x["decision"]["status"] for x in rows]
    if not multiple:
        return int(statuses[0]=="keep")
    # The minimum two cohorts must pass. All three earn twice the credit.
    return max(0,statuses.count("keep")-1)


@lru_cache(maxsize=None)
def describe(idea):
    return idea.describe()


class Planner:
    """One planner per seed and strategy. The version ladder changes one lever at a time."""
    def __init__(self,version,seed,families,memory):
        self.version=version
        self.level=VERSIONS.index(version)
        self.seed=seed
        self.families=tuple(families)
        if len(set(self.families))!=len(self.families) or not self.families or not set(families)<=set(FAMILIES):
            raise ValueError("unknown family")
        self.memory=memory
        self.counts=Counter()
        self.credits=Counter()
        self.seen=set()
        self.rank_ids=set()
        self.attempts=Counter()
        self.drivers=Counter()
        self.best={}
        self.failures={f:[] for f in families}
        self.used=Counter()
        self.events=Counter()
        self.n=0

    def ledger(self):
        return {k:dict(attempts=v,credit=self.credits[k]) for k,v in self.counts.items()}

    def _routes(self,family,cycle):
        # First pass establishes an anchor. Keep direct discovery and repair alive.
        routes=["explore"]
        if self.level>=1 and self.failures[family]:
            routes.append("rebuild")
        if self.level>=4:
            routes.append("event")
        def score(k):
            return (Fraction(self.credits[k],max(1,self.counts[k])), -self.counts[k])
        ranked=sorted(routes,key=score,reverse=True)
        forced={1:"explore",2:"rebuild",3:"event",5:"explore"}.get((cycle-1)%6+1)
        if forced in routes:
            ranked.remove(forced)
            ranked.insert(0,forced)
        return ranked

    def _propose(self,family,cycle,route):
        triggering=None
        if route=="rebuild":
            triggering=min(self.failures[family],key=lambda c:(self.used[c["source"]],
                          PRIORITY.index(c["cause"]),c["source"]))
            channels=REPAIR[triggering["cause"]]
        elif route=="event":
            channels=EVENTS
        else:
            channels=("plain",)
        windows=EVENT_WINDOWS if route=="event" else WINDOWS
        options=[]
        for channel in channels:
            for driver in drivers(family):
                if triggering and (driver==triggering["driver"] or
                                   channel==triggering["original"].split("/")[1]):
                    continue
                for w in windows:
                    item=Idea(driver,w,channel)
                    if item not in self.seen:
                        options.append(item)
        Random(f"cohort/{self.seed}/{family}/{cycle}/{route}").shuffle(options)
        def priority(item):
            alert=self.level>=3 and self.memory.caution(item.mechanism)
            focus=(self.events[item.channel] if route=="event" else channels.index(item.channel))
            return alert,focus,self.attempts[item.mechanism],self.drivers[item.driver]
        return sorted(options,key=priority),triggering

    def next(self,fingerprint):
        family=self.families[self.n%len(self.families)]
        cycle=self.n//len(self.families)+1
        routes=self._routes(family,cycle)
        rejected=[]
        for route in routes:
            candidates,trigger=self._propose(family,cycle,route)
            for item in candidates:
                desc=describe(item)
                key=desc["identity"]
                ref=self.memory.check(key) if self.level>=3 else None
                rank=None
                if ref is None:
                    rank=fingerprint(item)
                    if self.level>=3:
                        ref=self.memory.check(key,rank)
                    if not ref and rank in self.rank_ids:
                        ref=dict(match="within_arm_rank_duplicate")
                if ref is not None:
                    self.seen.add(item)
                    rejected.append(dict(identity=key,spec=asdict(item),rank_hash=rank,**ref))
                    continue
                return dict(candidate_id=f"{self.version}-{self.seed}-{self.n+1}",
                    parent_candidates=[trigger["source"]] if trigger else [],family=family,
                    idea=desc,rank_hash=rank,route=route,trigger=trigger,rejected=rejected,
                    allocation=dict(preferred=routes[0],cycle=cycle,prior=self.ledger(),
                                    basis="consensus" if self.level>=2 else "first_group"))
        raise ValueError("exhausted admissible candidates")

    def observe(self,trial):
        item=Idea(**trial["idea"]["spec"])
        if (trial["candidate_id"]!=f"{self.version}-{self.seed}-{self.n+1}" or item in self.seen
                or item.family!=self.families[self.n%len(self.families)]):
            raise ValueError("invalid trial order or repeated formula")
        self.n+=1
        self.seen.add(item)
        self.rank_ids.add(trial["rank_hash"])
        self.attempts[item.mechanism]+=1
        self.drivers[item.driver]+=1
        self.events[item.channel]+=1
        route=trial["route"]
        if trial["trigger"]:
            self.used[trial["trigger"]["source"]]+=1
        self.counts[route]+=1
        credit=reward(trial["rows"],self.level>=2)
        # Repeated windows cannot inflate the same economic mechanism's contribution.
        prior=self.best.get(item.mechanism,0)
        self.credits[route]+=max(0,credit-prior)
        self.best[item.mechanism]=max(prior,credit)
        cause=evidence(trial)
        if cause:
            self.failures[item.family].append(cause)


def shortlist(trials):
    """At most one representative per economic mechanism, before validation is opened."""
    winners={}
    def score(t):
        return sum(x["decision"]["status"]=="keep" for x in t["rows"])
    for t in trials:
        if t["consensus"]!="keep":
            continue
        key=t["idea"]["mechanism"]
        if key not in winners or score(t)>score(winners[key]):
            winners[key]=t
    return [row["candidate_id"] for row in winners.values()]
