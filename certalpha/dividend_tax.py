"""Scoped personal A-share cash-dividend tax audit, separate from cash posting.

FIFO is applied to daily net settlement changes, not gross intraday fills.
Bonus shares, restricted shares, institutions and pre-2015 regimes require
separate policies and are rejected. Broker debit timing is not invented.
"""
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
from .evaluation_protocol import content_hash

TAX_POLICY = {
 'schema':'certalpha.personal-cash-dividend-tax/v1',
 'investor_type':'domestic_individual_public_A_share_scenario',
 'not_a_declaration_of_user_tax_status':True,
 'record_dates_after':'2015-09-08', 'lot_matching':'FIFO on net end-of-day settlement changes',
 'holding_period':'acquisition through day before transfer settlement; natural calendar month/year',
 'rates':{'through_one_month':'0.20','above_month_through_year':'0.10','above_year':'0'},
 'cash_basis':'gross cash dividend per record-date share; no Atperdiv fallback',
 'debit_timing':'requires broker receipt; audit computes liability only and does not post guessed cash debit',
 'unsupported':['bonus/capitalization shares','restricted shares','institutional accounts','pre-policy events'],
 'sources':['https://www.chinatax.gov.cn/n810341/n810755/c1797427/content.html',
 'https://www.chinatax.gov.cn/chinatax/n810341/n810765/n812151/n812386/c1082457/content.html']}


def personal_rate(acquired, disposed):
    a,d=pd.Timestamp(acquired),pd.Timestamp(disposed)
    if a>=d: raise ValueError('transfer must follow acquisition')
    # Same-day-of-month boundaries are explicit. Month-end rollover requires
    # registration-system evidence, not pandas' implicit end-of-month clipping.
    month=a+pd.DateOffset(months=1); year=a+pd.DateOffset(years=1)
    if month.day!=a.day or year.day!=a.day:
        raise ValueError('month-end/leap-day tax boundary needs explicit convention evidence')
    if d<=month:return Decimal('.20')
    if d<=year:return Decimal('.10')
    return Decimal(0)


def cash_dividend_liabilities(net_settlements, events):
    """Rows: date, instrument, net_quantity; events: record_date/gross_cash... ."""
    lots, liabilities, seen = {}, [], set()
    days = sorted(set(str(r['date']) for r in net_settlements) | set(str(e['record_date']) for e in events))
    if any(e.get('split_numerator') != 1 or e.get('split_denominator') != 1 for e in events):
        raise ValueError('cash-only policy cannot certify share-credit taxation')
    if len({e['event_id'] for e in events})!=len(events):raise ValueError('duplicate dividend event')
    for e in events:
        if str(e['record_date'])<='2015-09-08':raise ValueError('unsupported tax regime')
        cash=Decimal(str(e['gross_cash_per_share']))
        if not cash.is_finite() or cash<0 or not e.get('source_ref'):raise ValueError('missing gross cash/source')
    for day in days:
        for r in sorted((r for r in net_settlements if str(r['date'])==day), key=lambda r:r['instrument']):
            code=r['instrument']; key=(day,code); qty=r['net_quantity']
            if key in seen or type(qty)is not int:raise ValueError('one integer net settlement per security/day required')
            seen.add(key); book=lots.setdefault(code,[])
            if qty>0:book.append({'acquired':day,'qty':qty,'events':[]})
            elif qty<0:
                needed=-qty
                if needed>sum(l['qty'] for l in book):raise ValueError('opening inventory or acquisition dates missing')
                for lot in book:
                    q=min(needed,lot['qty'])
                    if not q:continue
                    for event in lot['events']:
                        rate=personal_rate(lot['acquired'],day)
                        amount=Decimal(q)*Decimal(str(event['gross_cash_per_share']))*rate
                        liabilities.append({'date':day,'instrument':code,'event_id':event['event_id'],
                            'acquired':lot['acquired'],'quantity':q,'rate':str(rate),
                            'tax_cny_unrounded':str(amount),'cash_debit_at':None})
                    lot['qty']-=q;needed-=q
                    if not needed:break
        for event in (e for e in events if str(e['record_date'])==day):
            for lot in lots.get(event['instrument'],[]):
                if lot['qty']>0:lot['events'].append(event)
    total=sum((Decimal(r['tax_cny_unrounded']) for r in liabilities),Decimal(0))
    return {'policy':TAX_POLICY,'policy_sha256':content_hash(TAX_POLICY),'liabilities':liabilities,
            'tax_liability_cny':str(total.quantize(Decimal('.01'),rounding=ROUND_HALF_UP)),
            'cash_posting_complete':False,'terminal_unresolved_lots':[
                {'instrument':c,'acquired':l['acquired'],'quantity':l['qty'],
                 'event_ids':[e['event_id'] for e in l['events']]}
                for c,b in lots.items() for l in b if l['qty'] and l['events']]}
