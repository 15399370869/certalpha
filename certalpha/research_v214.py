"""Synthesize falsifiable driver/context interactions from completed development evidence."""
from dataclasses import asdict
from random import Random

from .economic_hypotheses import CONTEXTS, HYPOTHESES, hypothesis_for
from .factor_repair import MechanismFormula
from .research_contract import _valid
from .research_v29 import phase
from .research_v212 import Mechanisms, POLICY as PREVIOUS
from .search_evidence_journal import digest

VERSION="v2.14"
POLICY=dict(PREVIOUS, synthesis_step=5, contexts=digest(CONTEXTS),
            synthesis="parent_group_ic_contrast_rank_product", max_depth=1)


def contrasts(diag):
    """Never use historical returns. Evidence refers to the parent, not the unseen child."""
    for ctx,(label,_) in CONTEXTS.items():
        sample=diag.get("groups",{}).get(ctx,{})
        a,b=sample.get("high"),sample.get("low")
        if not _valid(a) or not _valid(b) or a["mean"]==b["mean"]:
            continue
        side="high" if a["mean"]>b["mean"] else "low"
        evidence={f"groups.{ctx}.{s}":{k:sample[s][k] for k in ("mean","days")} for s in ("high","low")}
        msg=f"父式在{label}{'高' if side=='high' else '低'}组的 IC 较高，新交互仍待验证"
        yield ctx,side,abs(a["mean"]-b["mean"]),evidence,msg


class Composer(Mechanisms):
    def recipe_priority(self, recipe, priority):
        return priority

    def allocation(self,task,n,parent,seen,diag,neutral,has_model):
        if has_model:
            raise ValueError("composition is offline only")
        if phase(n)!=POLICY["synthesis_step"]:
            return super().allocation(task,n,parent,seen,diag,neutral,has_model)
        recipes=[]
        driver=getattr(parent,"mechanism","")
        if driver.startswith("interaction:"):
            driver=driver.split(":")[1]
        for ctx,side,gap,evidence,msg in contrasts(diag):
            for key,h in HYPOTHESES.items():
                if h.family!=parent.family:
                    continue
                recipe=f"interaction:{key}:{ctx}:{side}"
                try:
                    child_h=hypothesis_for(recipe)
                except ValueError:
                    continue
                child=MechanismFormula(**dict(asdict(parent),mechanism=recipe))
                if child in seen:
                    continue
                # Favor distinct recipes, then direct extensions and the strongest measured contrast.
                priority=(self.tried[recipe],key!=driver,-gap,self.tried[key])
                priority=self.recipe_priority(recipe,priority)
                if priority is None:
                    continue
                lead=dict(id=recipe,anomaly=msg,evidence=evidence,explanation=child_h.prediction)
                recipes.append((priority,recipe,child,lead))
        if not recipes:
            return super().allocation(task,n,parent,seen,diag,neutral,has_model)
        Random(f"{task}/{n}/composition").shuffle(recipes)
        ranked=sorted(recipes,key=lambda r:r[0])[:POLICY["shortlist"]]
        menu={"mechanism="+k:f for _,k,f,_ in ranked}
        plans={"mechanism="+k:h for _,k,_,h in ranked}
        return menu,plans,dict(model_request=False,ordered_edits=list(menu),reserve_edit=next(iter(menu)),
            available=len(menu),plans_digest=digest(plans),branch_step=n,
            prior_separated=self.counts()[task],mechanism=ranked[0][1],
            generated_options=len(recipes))

    def stats(self):
        result=super().stats()
        keys={k:hypothesis_for(k).name for k in self.tried if k.startswith("interaction:")}
        result["mechanism_names"].update(keys)
        result["interactions"]=len(keys)
        result["interaction_trials"]=sum(self.tried[k] for k in keys)
        return result
