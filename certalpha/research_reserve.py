"""Offline reserve proposals. A failed request remains a failed request in all model metrics."""
import random

from .research_contract import recommendations
from .research_v28 import paired_menu


def reserve(task, n, parent, seen, diag, neutral=False):
    """Prepare an independent, deterministic fallback before any service response."""
    menu = {k:f for k,f in parent.children(neutral) if f not in seen}
    keys = paired_menu(task, n, menu, menu)
    if not keys:
        return None
    leads = recommendations(diag, parent, {k:menu[k] for k in keys})
    rng = random.Random(f"reserve/{task}/{n}")
    if n in (1,3) and leads:
        key = rng.choice(sorted(leads))
    elif n == 5:
        by_field = {}
        for key in keys:
            by_field.setdefault(key.split("=")[0], []).append(key)
        key = rng.choice(rng.choice(list(by_field.values())))
    else:
        key = rng.choice(keys)
    lead = leads.get(key,dict(id="explore", anomaly="独立规则探索", evidence={},
                              explanation="检验信号时效或强度变化是否改善组合净贡献"))
    return key, menu[key], lead
