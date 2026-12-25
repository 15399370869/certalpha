"""Source-bound opening facts and dated entitlement accounting for strict runs.

Auction outcomes are used only by the matcher, never to choose a signal or size
an order. This is still a participation-limited simulation, not broker fills.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import math
import pandas as pd
from .evaluation_protocol import content_hash
from .execution_schema import CorporateAction, MarketBar


def opening_records(rows, dates, codes):
    if rows is None:
        raise ValueError("strict opening model requires sourced opening auction observations")
    result = {}
    for row in rows:
        r = dict(row)
        d, code = pd.Timestamp(r["date"]).normalize(), str(r["instrument"]).zfill(6)
        if d not in dates or code not in codes:
            continue
        key = (d, code)
        r['date'], r['instrument'] = str(d.date()), code
        if key in result:
            raise ValueError("duplicate opening observation")
        if not r.get("source_ref") or len(str(r.get("source_sha256", ""))) != 64:
            raise ValueError("opening observation lacks source binding")
        auction = pd.Timestamp(r["auction_at"])
        status = pd.Timestamp(r["status_known_at"])
        # Explicit China local timestamps; status must precede order submission.
        if auction.tz is None or status.tz is None:
            raise ValueError("opening timestamps require timezone")
        local, known = auction.tz_convert("Asia/Shanghai"), status.tz_convert("Asia/Shanghai")
        if local.date() != d.date() or local.strftime("%H:%M:%S") != "09:25:00":
            raise ValueError("opening observation must identify the 09:25 auction")
        if known > local.normalize() + pd.Timedelta(hours=9, minutes=15):
            raise ValueError("opening status was not known at order submission")
        for f in ("listed", "st", "suspended", "buy_allowed", "sell_allowed"):
            if type(r.get(f)) is not bool:
                raise ValueError(f"unknown opening status: {f}")
        v = r.get("auction_volume_shares")
        if type(v) is not int or v < 0:
            raise ValueError("auction volume must be observed nonnegative integer shares")
        p = r.get("auction_price_cny")
        if not r["suspended"] and (p is None or not math.isfinite(float(p)) or float(p) <= 0):
            raise ValueError("missing auction price")
        # At a price limit, participation volume alone cannot establish queue
        # priority; these explicit side flags must be false unless queue evidence
        # is supplied by a future, separately versioned matching model.
        for field in ("at_upper_limit", "at_lower_limit"):
            if type(r.get(field)) is not bool:
                raise ValueError("unknown auction limit state")
        result[key] = r
    return result


def opening_bar(row):
    if row["suspended"] or row["auction_volume_shares"] == 0:
        return None
    price = row["auction_price_cny"]
    return MarketBar.from_record({"date": row["date"], "instrument": row["instrument"],
        "open": price, "high": price, "low": price, "close": price,
        "volume": row["auction_volume_shares"], "amount": float(price) * row["auction_volume_shares"],
        "limit_up": price if row["at_upper_limit"] else None,
        "limit_down": price if row["at_lower_limit"] else None,
        "is_suspended": row["suspended"]})


class SettlementBook:
    """Record-date rights, ex-date receivables, dated payment and share release.

    All amounts are settled in integer cents *after* multiplying shares; this
    preserves sub-cent per-share dividends. Source fields must be mapped and
    verified upstream. Unknown payment/share availability dates are rejected.
    """
    def __init__(self, rows, initial_date, *, fractional_policy='require_exact'):
        if fractional_policy not in ('require_exact', 'floor', 'ceil'):
            raise ValueError('unknown fractional share policy')
        self.fractional_policy = fractional_policy
        ids = [r.get('event_id') for r in rows]
        if len(ids) != len(set(ids)): raise ValueError('duplicate corporate event ID')
        from .rights_settlement import RightsSettlement
        self.rights = RightsSettlement([r for r in rows if r.get('kind') == 'RIGHTS_ISSUE'], initial_date)
        rows = [r for r in rows if r.get('kind') != 'RIGHTS_ISSUE']
        self.rows = []
        self.history = {str(initial_date): {}}
        self.receivables = {}
        self.locked = {}
        self.issued = set()
        self.audit = []
        self.created_today = []
        self.paid_today = []
        self.fractional_today = []
        seen = set()
        for row in rows:
            r = dict(row)
            from .production_anomalies import audit_rows, action_rows, require_report, day
            event_day=day(r.get('ex_date'));initial=str(initial_date)
            require_report(audit_rows(action_rows([r]),kind='corporate_action',
                source='strict_settlement_event/'+str(r.get('source_ref','UNKNOWN')),source_sha256=content_hash(r),
                start=min(initial,event_day) if event_day else initial,end=max(initial,event_day) if event_day else initial))
            required = {'cash_dividend_per_share', 'split_numerator', 'split_denominator'}
            if required - set(r):
                raise ValueError('unknown cash/share entitlement; missing is not zero')
            r["instrument"] = str(r["instrument"]).zfill(6)
            key = r.get("event_id")
            if not key or key in seen or not r.get("source_ref"):
                raise ValueError("corporate event needs unique ID and source")
            seen.add(key)
            for f in ("record_date", "ex_date"):
                r[f] = str(pd.Timestamp(r[f]).date())
            if r["record_date"] >= r["ex_date"]:
                raise ValueError("record date must precede ex date")
            cash = Decimal(str(r["cash_dividend_per_share"]))
            if not cash.is_finite() or cash < 0:
                raise ValueError("invalid cash dividend")
            if cash:
                if not r.get("pay_date") or not r.get("cash_tax_basis"):
                    raise ValueError("missing payment date or tax basis")
                r["pay_date"] = str(pd.Timestamp(r["pay_date"]).date())
                if r["pay_date"] < r["ex_date"]:
                    raise ValueError("payment before ex date")
                # A date-only payment record does not establish cash at opening.
                # Without an account availability timestamp, hold it as receivable
                # through that date and release on the next simulated session.
                if r.get("cash_available_at"):
                    available = pd.Timestamp(r["cash_available_at"])
                    if available.tz is None or str(available.tz_convert('Asia/Shanghai').date()) < r['pay_date']:
                        raise ValueError('invalid cash availability timestamp')
            n, den = r.get("split_numerator", 1), r.get("split_denominator", 1)
            if any(type(v) is not int or v <= 0 for v in (n, den)) or n < den:
                raise ValueError("strict settlement supports only verified bonus/share credits")
            if n != den:
                if not r.get("share_available_date"):
                    raise ValueError("missing bonus share availability date")
                r["share_available_date"] = str(pd.Timestamp(r["share_available_date"]).date())
                if r["share_available_date"] < r["ex_date"]:
                    raise ValueError("share availability before ex date")
            r["split_numerator"], r["split_denominator"] = n, den
            self.rows.append(r)

    @property
    def receivable_cents(self):
        return sum(x["cash_cents"] for x in self.receivables.values())

    def before_open(self, day, positions, *, residual_prices_cny=None):
        day = str(day)
        actions = []
        self.created_today, self.paid_today = [], []
        self.fractional_today = []
        for r in self.rows:
            key, code = r["event_id"], r["instrument"]
            if r["ex_date"] != day or key in self.issued:
                continue
            if r["record_date"] not in self.history:
                raise ValueError("record-date holdings unavailable: " + key)
            qty = self.history[r["record_date"]].get(code, 0)
            cash = int((Decimal(qty) * Decimal(str(r.get("cash_dividend_per_share", 0))) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))
            if cash:
                self.receivables[key] = {"event_id": key, "instrument": code,
                    "cash_cents": cash, "pay_date": r["pay_date"],
                    "cash_available_at": r.get('cash_available_at')}
                self.created_today.append(dict(self.receivables[key]))
            extra, fraction = divmod(qty * (r["split_numerator"] - r["split_denominator"]), r["split_denominator"])
            if fraction and self.fractional_policy == 'require_exact':
                raise ValueError("unverified fractional share allocation: " + key)
            floor_extra = extra
            if fraction and self.fractional_policy == 'ceil':
                extra += 1
            if extra:
                actions.append(CorporateAction.from_record({"ex_date": day, "instrument": code,
                    "kind": "SHARE_CREDIT", "share_credit_qty": extra, "source_ref": r["source_ref"]}))
                self.locked[key] = {"instrument": code, "quantity": extra,
                                    "available_date": r["share_available_date"]}
            self.issued.add(key)
            entry = {"date": day, "event_id": key, "record_quantity": qty,
                     "receivable_created_cents": cash, "shares_created": extra}
            if self.fractional_policy != 'require_exact':
                mark = (residual_prices_cny or {}).get(code)
                residual = Decimal(fraction) / Decimal(r['split_denominator'])
                entry.update(fractional_policy=self.fractional_policy,
                    theoretical_extra_numerator=qty*(r['split_numerator']-r['split_denominator']),
                    theoretical_extra_denominator=r['split_denominator'],
                    floor_extra_shares=floor_extra, residual_numerator=fraction,
                    residual_denominator=r['split_denominator'],
                    residual_mark_price_cny=str(mark) if mark is not None else None,
                    theoretical_residual_value_cny=str(residual*Decimal(str(mark))) if mark is not None else None,
                    residual_value_is_cash=False, actual_allocation_observed=False)
            self.audit.append(entry)
            if self.fractional_policy != 'require_exact':
                self.fractional_today.append(dict(entry))
        for key, r in list(self.receivables.items()):
            available = (pd.Timestamp(r['cash_available_at']) <= pd.Timestamp(day + 'T09:15:00+08:00')
                         if r.get('cash_available_at') else r['pay_date'] < day)
            if available:
                actions.append(CorporateAction.from_record({"ex_date": day, "instrument": r["instrument"],
                    "kind": "CASH_PAYMENT", "cash_amount_cents": r["cash_cents"], "source_ref": key}))
                self.paid_today.append(dict(r))
                del self.receivables[key]
        self.locked = {k: v for k, v in self.locked.items() if v["available_date"] > day}
        # New purchases cannot augment this inventory until the next session.
        saleable = dict(positions)
        for a in actions:
            if a.kind == "SHARE_CREDIT":
                saleable[a.instrument] = saleable.get(a.instrument, 0) + a.share_credit_qty
        for r in self.locked.values():
            saleable[r["instrument"]] = saleable.get(r["instrument"], 0) - r["quantity"]
        if any(q < 0 for q in saleable.values()):
            raise ValueError("locked inventory exceeds holdings")
        rights_actions = self.rights.before_open(day, self.history)
        actions.extend(rights_actions)
        for a in rights_actions:
            if a.kind == 'RIGHTS_CREDIT':
                saleable[a.instrument] = saleable.get(a.instrument, 0) + a.share_credit_qty
        self.saleable_today = dict(saleable)
        return actions, saleable

    def after_close(self, day, positions, *, prices=None):
        self.history[str(day)] = dict(positions)
        return {"rights": self.rights.after_close(str(day), prices or {}),
                "sellable_at_open": getattr(self, 'saleable_today', {}),
                "receivable_cents": self.receivable_cents,
                "receivables": list(self.receivables.values()), "locked_shares": list(self.locked.values()),
                "created_receivables": list(self.created_today), "paid_receivables": list(self.paid_today),
                **({'fractional_share_assumptions':list(self.fractional_today)}
                   if self.fractional_policy != 'require_exact' else {})}


def compare_execution_journals(candidate, baseline):
    """Same realised calendar, cash, universe, inputs and execution rules only."""
    from .trade_journal import validate_journal
    if candidate.get('complete') is not True or baseline.get('complete') is not True:
        raise ValueError('cannot compute delta U from a partial journal')
    cr, br = validate_journal(candidate), validate_journal(baseline)
    if candidate["dates"] != baseline["dates"] or candidate["initial_date"] != baseline["initial_date"]:
        raise ValueError("benchmark calendar mismatch; no inner join or date replacement")
    if candidate["initial_cash_cents"] != baseline["initial_cash_cents"]:
        raise ValueError("benchmark capital mismatch")
    for key in ("protocol_hash", "effective_policy", "rebalance_days", "data_hash", "cost_hash", "universe_hash", "execution_inputs_hash"):
        if key not in candidate["identity"] or candidate["identity"][key] != baseline["identity"].get(key):
            raise ValueError("benchmark identity mismatch: " + key)
    c = candidate["daily"][-1]["equity_cents"] / candidate["initial_cash_cents"] - 1
    b = baseline["daily"][-1]["equity_cents"] / baseline["initial_cash_cents"] - 1
    return {"utility": "compounded net return", "candidate_net_return": c,
            "baseline_net_return": b, "delta_u": c - b, "n_sessions": len(cr),
            "candidate_journal_sha256": candidate["sha256"], "baseline_journal_sha256": baseline["sha256"],
            "independent_evaluation": False}
