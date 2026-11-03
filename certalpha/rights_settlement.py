"""Explicit fully-funded rights subscriptions shared by production account paths.

Pending subscriptions are carried at cost before ex date and at raw close after
ex date. This is a deterministic simulation valuation, not a broker allocation.
"""
from decimal import Decimal, ROUND_HALF_UP
from datetime import date
from .execution_schema import CorporateAction


def cents(value):
    d = Decimal(str(value))
    if not d.is_finite() or d < 0: raise ValueError('invalid rights amount')
    return int((d * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))


class RightsSettlement:
    def __init__(self, rows, initial_date):
        self.rows, self.pending, self.done = [], {}, set()
        self.last_value_cents = 0
        for row in rows:
            r = dict(row)
            for f in ('event_id', 'instrument', 'source_ref', 'source_sha256', 'record_date',
                      'payment_date', 'ex_date', 'share_available_date', 'known_at', 'decision_at',
                      'subscription_decision', 'rights_ratio', 'subscription_price'):
                if r.get(f) is None: raise ValueError('rights field missing: ' + f)
            if not r['event_id'] or any(x['event_id'] == r['event_id'] for x in self.rows): raise ValueError('duplicate rights event')
            if not r['source_ref'] or len(r['source_sha256']) != 64: raise ValueError('rights source binding missing')
            for f in ('record_date', 'payment_date', 'ex_date', 'share_available_date'):
                r[f] = date.fromisoformat(r[f]).isoformat()
            if not str(initial_date) <= r['record_date'] < r['payment_date'] <= r['ex_date'] <= r['share_available_date']:
                raise ValueError('rights dates or opening entitlement unavailable')
            import pandas as pd
            known, decision = pd.Timestamp(r['known_at']), pd.Timestamp(r['decision_at'])
            if known.tz is None or decision.tz is None or not known <= decision < pd.Timestamp(r['payment_date']+'T09:15:00+08:00'):
                raise ValueError('rights decision or source not available before payment')
            if r['subscription_decision'] not in ('subscribe_all', 'decline'): raise ValueError('explicit subscription decision required')
            r['instrument'] = str(r['instrument']).zfill(6)
            for f in ('rights_ratio', 'subscription_price'):
                d = Decimal(str(r[f]))
                if not d.is_finite() or d < 0: raise ValueError('invalid rights input')
            self.rows.append(r)
        self.instruments = {r['instrument'] for r in self.rows}

    def before_open(self, day, history):
        self.created, self.released = [], []
        actions = []
        for r in self.rows:
            key = r['event_id']
            if key not in self.done and day > r['payment_date']:
                raise ValueError('calendar missed rights payment: ' + key)
            if day == r['payment_date'] and key not in self.done:
                if r['record_date'] not in history: raise ValueError('rights record holdings unavailable')
                qty = Decimal(history[r['record_date']].get(r['instrument'], 0)) * Decimal(str(r['rights_ratio']))
                if r['subscription_decision'] == 'decline': qty = Decimal(0)
                if qty != qty.to_integral_value(): raise ValueError('fractional rights allocation requires evidence')
                self.done.add(key)
                if qty:
                    item = {'event_id': key, 'instrument': r['instrument'], 'quantity': int(qty),
                            'cost_cents': cents(qty * Decimal(str(r['subscription_price']))),
                            'ex_date': r['ex_date'], 'available_date': r['share_available_date'],
                            'source_ref': r['source_ref'], 'source_sha256': r['source_sha256']}
                    self.pending[key] = item
                    self.created.append(dict(item))
                    actions.append(CorporateAction.from_record(dict(ex_date=day, instrument=r['instrument'],
                        kind='RIGHTS_DEBIT', cash_amount_cents=item['cost_cents'], source_ref=key)))
        for key, item in list(self.pending.items()):
            if day >= item['available_date']:
                actions.append(CorporateAction.from_record(dict(ex_date=day, instrument=item['instrument'],
                    kind='RIGHTS_CREDIT', share_credit_qty=item['quantity'], subscription_basis_cents=item['cost_cents'], source_ref=key)))
                self.released.append(dict(item)); del self.pending[key]
        return actions

    def after_close(self, day, prices):
        marks = {}
        for item in self.pending.values():
            if day >= item['ex_date']:
                px = cents(prices[item['instrument']])
                if px <= 0: raise ValueError('pending rights valuation missing')
                marks[item['instrument']] = px
        value = sum(x['cost_cents'] if day < x['ex_date'] else x['quantity']*marks[x['instrument']] for x in self.pending.values())
        self.last_value_cents = value
        return dict(created=getattr(self, 'created', []), released=getattr(self, 'released', []),
                    pending=list(self.pending.values()), marks_cents=marks, pending_value_cents=value,
                    valuation_policy='cost_before_ex_raw_close_after_ex')


def reconcile_rights(pending, snapshot, day, d):
    actions = day.get('corp_actions_applied', [])
    debits = {a['source_ref']: -a['cash_cents'] for a in actions if a['kind']=='RIGHTS_DEBIT'}
    credits = {a['source_ref']: a for a in actions if a['kind']=='RIGHTS_CREDIT'}
    if len(debits) != len(snapshot.get('created', [])) or len(credits) != len(snapshot.get('released', [])):
        raise ValueError('rights action/settlement count mismatch')
    for r in snapshot.get('created', []):
        if r['event_id'] in pending or debits.get(r['event_id']) != r['cost_cents']: raise ValueError('rights debit mismatch')
        pending[r['event_id']] = r
    for r in snapshot.get('released', []):
        if pending.pop(r['event_id'], None) != r or d < r['available_date']: raise ValueError('rights premature release')
        a = credits[r['event_id']]
        if a.get('share_credit_qty') != r['quantity'] or a.get('subscription_basis_cents') != r['cost_cents']:
            raise ValueError('rights released quantity/cost mismatch')
    if list(pending.values()) != snapshot.get('pending', []): raise ValueError('pending rights continuity mismatch')
    value = sum(r['cost_cents'] if d < r['ex_date'] else r['quantity']*snapshot['marks_cents'][r['instrument']] for r in pending.values())
    if value != snapshot.get('pending_value_cents', 0): raise ValueError('pending rights value mismatch')
    return value
