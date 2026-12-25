"""Proposal-only interface. No evaluator, validation labels or selection authority."""
import json
import math

from .factor_repair import WINDOWS
from .research_contract import FALSIFIER, Rejected, change, mechanism, options


def nearest(menu, parent):
    # First exhaust V1's sparse menu, then fill integer windows for larger budgets.
    return min((k for k in menu if k.startswith("window=")),
               key=lambda k: (menu[k].window not in WINDOWS,
                              abs(math.log(menu[k].window / parent.window)), menu[k].window))


def propose(arm, parent, menu, history, diagnostics, rng, model=None, *, candidates=None, standalone=False):
    """C receives no outcome history. F uses another task's same-stage diagnostic snapshot."""
    plans = options(arm, diagnostics, parent, menu) if candidates is None else candidates
    if not plans:
        raise Rejected("no_directed_edit")
    choices = list(plans)
    rng.shuffle(choices)
    if arm == "A":
        return choices[0], "随机取一个合法单步修改，检验扣费后增量"
    if arm == "B":
        return nearest(menu, parent), "邻近窗口可能更贴合固定五日收益周期"
    memory = [{k: row[k] for k in ("edit","expression","status","parent_net_delta") if k in row}
              for row in history[-8:]] if arm in "DEF" else []
    if model is None:
        if arm in "EF":
            edit = next(iter(plans))
            return edit, plans[edit]["explanation"]
        failed = {r["edit"].split("=")[0] for r in memory if r.get("edit") and r["status"] != "keep"}
        edit = next((k for k in choices if k.split("=")[0] not in failed), choices[0])
        return edit, "检验信号时效或强度变化是否改善组合净贡献"

    # The model references a local observation by ID. It cannot supply observation values.
    directions = {k:change(parent,menu[k],k)["direction"] for k in choices}
    claims = {lead["id"]:dict(anomaly=lead["anomaly"], evidence=lead["evidence"])
              for lead in plans.values()}
    payload = dict(parent=parent.code(), parent_window=parent.window, parent_smooth=parent.smooth,
                   allowed_edits=choices, memory=memory, diagnostics=claims if arm in "EF" else None,
                   bindings={k:[plans[k]["id"],directions[k]] for k in choices},
                   objective="Improve paired Top20 net returns vs parent and root. "
                             "Equal blend with trend60, next open to fifth close, fees 3/13 bp.",
                   falsifier=FALSIFIER)
    if standalone:
        from .research_v213 import FALSIFIER as SINGLE_RULE
        payload.update(objective="Improve standalone Top20 net returns vs parent and root. "
                                 "Rank by candidate alone, next open to fifth close, fees 3/13 bp.",
                       falsifier=SINGLE_RULE)
    from .proposal_review import edit_reviews
    payload['proposal_reviews']=edit_reviews(arm,plans,history)
    reply = json.loads(model.chat(
        'First review previous attempts, failure causes and the budget rationale in proposal_reviews. '
        'Your selected edit also selects its three answers. '
        'Choose one allowed edit and copy its [evidence_id,direction] from bindings. '
        'Return JSON only {"edit":"...", "evidence_id":"...", "direction":"...", "hypothesis":"..."}. '
        'Hypothesis must be a concise Chinese economic mechanism explaining the evidence. '
        'No numbers, formulas, edit instructions, window descriptions, scores or markdown. '
        'Do not change execution. The program binds the observation, code change and test.',
        json.dumps(payload, ensure_ascii=False, allow_nan=False)))
    if getattr(model, "last_model", None) != getattr(model, "model", None):
        raise Rejected("unconfirmed model identity")
    if not isinstance(reply, dict) or set(reply) != {"edit", "hypothesis", "evidence_id", "direction"}:
        raise Rejected("invalid_schema")
    key = reply["edit"]
    if not isinstance(key, str) or key not in plans:
        raise Rejected("unsupported_edit")
    if reply["evidence_id"] != plans[key]["id"]:
        raise Rejected("evidence_mismatch")
    if reply["direction"] != directions[key]:
        raise Rejected("direction_conflict")
    return key, mechanism(reply["hypothesis"], change(parent,menu[key],key))
