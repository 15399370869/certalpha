"""Paired V2.8 menus and a campaign-wide request governor. No audit-period inputs."""
import json
import random
import threading
import time

from .factor_repair import WINDOWS
from .research_contract import FALSIFIER, Rejected, change, mechanism, recommendations

VERSION = "v2.8"
ARMS = dict(A="random", B="nearest_window", C="four_field_memory", D="option_id_memory",
            E="guided_exploration", F="shuffled_exploration")
POLICY = dict(rounds=["mixed", "local", "mixed", "explore", "mixed"],
              paired_menus=["CD", "EF"], request_spacing_s=4.2, cooldown_s=45, request_cap=160,
              primary=["matched_receipts", "evaluated_per_budget_D_minus_C", "E_minus_F_paired_net"],
              minimum_receipt_fraction=.90, max_calls_per_slot=1)


def paired_menu(task, n, own, other):
    """Freeze the intersection of legal edits before either sibling submits."""
    family, seed, _ = task.split("-")
    rng = random.Random(f"{family}/{seed}/{n}/paired")
    common = sorted(own.keys() & other.keys())
    windows = [k for k in common if k.startswith("window=")]
    rest = [k for k in common if k not in windows]
    phase = POLICY["rounds"][(n-1) % 5]
    if phase == "local":
        # Use a fixed ladder, independent of either arm's diagnostic scores.
        keys = [k for k in windows if int(k.split("=")[1]) in WINDOWS] or windows
    elif phase == "explore":
        keys = rng.sample(windows, min(6, len(windows)))
    else:
        ladder = [k for k in windows if int(k.split("=")[1]) in WINDOWS]
        keys = rest + rng.sample(ladder or windows, min(4, len(ladder or windows)))
    rng.shuffle(keys)
    return keys


def plans_for(arm, diagnostics, parent, menu, keys):
    allowed = {k:menu[k] for k in keys}
    leads = recommendations(diagnostics, parent, allowed) if arm in "EF" else {}
    return {k:leads.get(k, dict(id="explore", anomaly="预留探索，不宣称已有诊断支持", evidence={},
                                explanation="检验不同信号记忆或价格反应特征的稳健性")) for k in keys}


def choose(arm, parent, menu, plans, history, model, diagnostics):
    if not plans:
        raise Rejected("no_directed_edit")
    keys = list(plans)
    if model is None:
        k = next((k for k in keys if plans[k]["id"] != "explore"), keys[0])
        return k, plans[k]["explanation"]
    legacy = arm == "C"
    rows = []
    for i,k in enumerate(keys,1):
        diff = change(parent, menu[k], k)
        rows.append(dict(option_id=i, edit=k, evidence_id=plans[k]["id"], direction=diff["direction"]))
    payload = dict(parent=parent.code(), parent_window=parent.window, parent_smooth=parent.smooth,
                   options=rows, diagnostics={v["id"]:dict(anomaly=v["anomaly"], evidence=v["evidence"])
                       for v in plans.values() if v["id"] != "explore"},
                   memory=[{k:r[k] for k in ("edit","expression","status","parent_net_delta") if k in r}
                           for r in history[-8:]],
                   objective="Improve Top20 paired net vs parent and root, equal blend with trend60, next open to fifth close, fees 3/13 bp.",
                   falsifier=FALSIFIER)
    if arm in "EF":
        payload["observations"] = {k:diagnostics.get(k) for k in ("standalone","composite","horizons","last_test")}
    fields = ('Copy edit, evidence_id and direction exactly from the selected row. '
              'Return only JSON {"edit":"...", "evidence_id":"...", "direction":"...", "hypothesis":"..."}. '
              if legacy else 'Return only JSON {"option_id":integer, "hypothesis":"..."}. ')
    prompt = ("Choose one option. Explore rows are unproven alternatives, never claim evidence for them. "
              + fields + "Hypothesis is only a short Chinese economic mechanism, e.g. 市场反应迟缓可能使信息持续传导。"
              "Do not mention edits, window, lookback, direction, parameters, numbers, scores, instructions or markdown.")
    from .proposal_review import edit_reviews
    payload['proposal_reviews']=edit_reviews(arm,plans,history)
    prompt='First review the three answers in proposal_reviews. Selecting an edit also selects its review. '+prompt
    raw = model.chat(prompt, json.dumps(payload, ensure_ascii=False, allow_nan=False))
    if not model.model or model.last_model != model.model:
        raise Rejected("unconfirmed model identity")
    try:
        reply = json.loads(raw)
    except (ValueError, TypeError):
        raise Rejected("invalid_json") from None
    required = {"edit","evidence_id","direction","hypothesis"} if legacy else {"option_id","hypothesis"}
    if type(reply) is not dict or set(reply) != required:
        raise Rejected("invalid_schema")
    if legacy:
        k = reply["edit"]
        if type(k) is not str or k not in plans:
            raise Rejected("unsupported_edit")
        if reply["evidence_id"] != plans[k]["id"]:
            raise Rejected("evidence_mismatch")
        if reply["direction"] != change(parent, menu[k], k)["direction"]:
            raise Rejected("direction_conflict")
    else:
        i = reply["option_id"]
        if type(i) is not int or not 1 <= i <= len(keys):
            raise Rejected("invalid_option_id")
        k = keys[i-1]
    try:
        return k, mechanism(reply["hypothesis"], change(parent, menu[k], k))
    except Rejected as exc:
        if str(exc) != "mechanism_contains_instruction":
            raise
        text = reply["hypothesis"]
        raise Rejected("mechanism_number" if any(c.isdigit() for c in text)
                       else "mechanism_word_or_symbol") from None


class Governor:
    def __init__(self, out, cap, clock=time.monotonic, sleep=time.sleep):
        self.out, self.cap = out, min(cap, POLICY["request_cap"])
        self.clock, self.sleep = clock, sleep
        self.seen, self.lock = set(), threading.Lock()
        self.next, self.errors = 0., 0

    def acquire(self, cid):
        while True:
            with self.lock:
                if (self.out/"cancel.request").exists():
                    raise InterruptedError("cancelled")
                if cid in self.seen or len(self.seen) >= self.cap:
                    raise RuntimeError("model budget exhausted")
                now = self.clock()
                delay = self.next-now
                if delay <= 0:
                    self.seen.add(cid)
                    self.next = now+POLICY["request_spacing_s"]
                    return
            self.sleep(min(1., delay))

    def finish(self, status, retry_after=None):
        with self.lock:
            if status in (429, 502, 503, 504):
                self.errors = min(3, self.errors+1)
                pause = max(float(retry_after or 0), POLICY["cooldown_s"]*2**(self.errors-1))
                self.next = max(self.next, self.clock()+pause)
            elif status == 200:
                self.errors = 0
