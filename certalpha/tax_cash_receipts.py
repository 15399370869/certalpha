"""Observed tax debits; never infer broker debit times from sale dates."""
import hashlib
from pathlib import Path
import pandas as pd
from .execution_schema import CorporateAction


def tax_debit_actions(rows, *, account_id):
    if not account_id:raise ValueError('tax debit account binding required')
    seen=set();out={}
    for r in rows:
        key=r['receipt_id']
        if key in seen:raise ValueError('duplicate tax debit receipt')
        seen.add(key)
        if r['account_id']!=account_id:raise ValueError('tax debit from different account')
        if not r.get('liability_id'):raise ValueError('tax debit needs liability linkage')
        amount=r['amount_cents']
        if type(amount)is not int or amount<=0:raise ValueError('invalid tax debit amount')
        source=Path(r['source_ref'])
        if hashlib.sha256(source.read_bytes()).hexdigest()!=r['source_sha256']:raise ValueError('tax receipt source changed')
        at,known=pd.Timestamp(r['debited_at']),pd.Timestamp(r['known_at'])
        if at.tz is None or known.tz is None:raise ValueError('tax receipt timestamps require timezone')
        at,known=at.tz_convert('Asia/Shanghai'),known.tz_convert('Asia/Shanghai')
        opening=at.normalize()+pd.Timedelta(hours=9,minutes=15)
        if at>opening or known<at or known>opening:
            raise ValueError('intraday/late-known debit requires an intraday cash event model')
        action=CorporateAction.from_record({'ex_date':str(at.date()),'instrument':r['instrument'],
            'kind':'TAX_DEBIT','cash_amount_cents':amount,
            'source_ref':key+'|'+r['liability_id']+'|'+str(source.resolve())})
        out.setdefault(str(at.date()),[]).append(action)
    return out
