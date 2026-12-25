"""Quality-aware development search. Rejected trials never become incumbents by default."""
from collections import Counter
from fractions import Fraction

from . import research_v210, research_v29
from .factor_repair import Formula
from .research_contract import GATE
from .search_evidence_journal import digest

VERSION = "v2.11"
POLICY = dict(research_v210.POLICY, repair_steps=[3, 5], max_repairs_per_miss=1,
              required_comparators=["root", "parent", "incumbent"],
              priority="retained_separated_then_partial_then_breadth")


def gap(decision):
    """Only repair a candidate that cleared exactly one of the two gates."""
    if decision["status"] != "discard":
        return None
    net = min(decision[k+"_net_delta"] for k in ("parent", "root")) - GATE.min_net_gain
    ic = min(decision[p+k+"_ic_delta"] + GATE.max_ic_loss
             for p in ("", "composite_") for k in ("parent", "root"))
    level = min(decision["child_ic"], decision["composite_child_ic"])
    if net >= 0 and (ic < 0 or level <= 0):
        return "ic", min(ic, level) / GATE.max_ic_loss
    if net < 0 and ic >= 0 and level > 0:
        return "net", net / GATE.min_net_gain
    return None


def guarded(judge, root, parent, incumbent, child):
    outcome = judge(root, parent, child)
    if parent is incumbent:
        return outcome
    check = judge(root, incumbent, child)
    outcome["incumbent_check"] = check
    if check["status"] == "insufficient" or (outcome["status"] == "keep" and check["status"] != "keep"):
        outcome.update(status=check["status"], reason="incumbent_"+check["reason"])
    return outcome


class Quality(research_v210.Diversity):
    def __init__(self, tasks, budget):
        super().__init__(tasks, budget)
        self.misses = {}
        self.repaired = {}
        self.incumbents = {t:t+"/0" for t in tasks}

    def observe(self, task, proposal, result):
        super().observe(task, proposal, result)
        cid = result["candidate_id"]
        parent = proposal["parent_candidates"][0]
        if parent != self.incumbents[task]:
            # Charge the attempt even on execution failure. No chains of rejected anchors.
            self.repaired[parent] = cid
            return self._advance(task, cid)
        if result["status"] == "EVALUATED":
            miss = gap(result["decision"])
            if miss:
                self.misses[cid] = (parent, Formula(**proposal["formula"]), *miss)
        self._advance(task, cid)

    def _advance(self, task, cid):
        if cid in self.retained:
            self.incumbents[task] = cid

    def pending(self, task):
        return [cid for cid,(base,*_) in self.misses.items()
                if base == self.incumbents[task] and cid not in self.repaired
                and cid not in self.unknown]

    def anchor(self, task, n, seen, neutral):
        if research_v29.phase(n) in POLICY["repair_steps"]:
            def rank(cid):
                return (cid not in self.neighbors, self.misses[cid][3])
            for cid in sorted(self.pending(task), key=rank, reverse=True):
                formula = self.misses[cid][1]
                if any(k.split("=")[0] != self.fields[cid] and f not in seen
                       for k,f in formula.children(neutral)):
                    return cid
        return self.incumbents[task]

    def allocation(self, task, n, parent, seen, diag, neutral, has_model):
        anchor = self.anchor(task, n, seen, neutral)
        incumbent = self.incumbents[task]
        if anchor == incumbent:
            menu, plans, meta = super().allocation(task,n,parent,seen,diag,neutral,has_model)
            return menu, plans, dict(meta, anchor=anchor, incumbent=incumbent, repair=None)
        _, formula, missing, _ = self.misses[anchor]
        if parent != formula:
            raise ValueError("repair anchor mismatch")
        menu, plans, backup = research_v29.prepare(task,n,parent,seen,diag,neutral)
        allowed = [k for k in plans if k.split("=")[0] != self.fields[anchor]]
        if not allowed:
            # Use the registered grammar even when the sampled menu has one field left.
            from .research_v28 import plans_for
            allowed = sorted(k for k in menu if k.split("=")[0] != self.fields[anchor])
            plans = plans_for("E",diag,parent,menu,allowed)
        priority = (["condition","smooth","window","curve"] if missing == "ic"
                    else ["condition","curve","smooth","window"])
        used = Counter(self.fields[c] for c in self.paths if c.startswith(task+"/"))
        def rank(k):
            field = k.split("=")[0]
            return (plans[k]["id"]=="explore", priority.index(field), used[field], k!=backup)
        keys = sorted(allowed,key=rank)[:POLICY["shortlist"]]
        plans = {k:plans[k] for k in keys}
        return menu,plans,dict(model_request=has_model and len(keys)>1,
            ordered_edits=keys, reserve_edit=keys[0], available=len(keys), plans_digest=digest(plans),
            branch_step=n, prior_separated=self.counts()[task], anchor=anchor,
            incumbent=incumbent, repair=missing)

    def block_rank(self, task, distinct):
        good = self.retained - self.neighbors - self.unknown
        count = sum(c.startswith(task+"/") for c in good)
        return (Fraction(count, self.spent[task]), min(len(self.pending(task)),2),
                *super().block_rank(task, distinct))

    def stats(self):
        repairs = set(self.repaired.values())
        qualified = self.retained - self.neighbors - self.unknown
        return dict(super().stats(), repairs=len(repairs), repair_kept=len(repairs & self.retained),
                    qualified=sorted(qualified), repair_qualified=sorted(qualified & repairs))
