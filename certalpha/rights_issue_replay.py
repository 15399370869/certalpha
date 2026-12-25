"""Explicit rights subscription accounting; new shares stay locked until listing."""
from decimal import Decimal


def D(x):
    value=Decimal(str(x))
    if not value.is_finite(): raise ValueError('non-finite rights input')
    return value


def ex_reference(previous_close, subscription_price, actual_new_shares, previous_shares):
    p,k,n,o=map(D,(previous_close,subscription_price,actual_new_shares,previous_shares))
    if p<=0 or k<0 or n<0 or o<=0: raise ValueError('invalid rights reference')
    return (p*o+k*n)/(o+n)


def replay_subscription(prices, *, old_shares, cash, ratio, subscription_price,
                        payment_date, ex_date, available_date):
    old,balance,q,k=map(D,(old_shares,cash,ratio,subscription_price))
    new=old*q
    if old<0 or q<0 or k<0 or balance<0 or new!=new.to_integral_value():
        raise ValueError('fractional or invalid entitlement requires registrar allocation')
    if not payment_date<=ex_date<=available_date:raise ValueError('invalid rights dates')
    if balance<new*k:raise ValueError('insufficient subscription cash')
    days=[r['date'] for r in prices]
    if days!=sorted(set(days)) or payment_date not in days or ex_date not in days or available_date not in days:
        raise ValueError('replay calendar misses event or has duplicates')
    paid=False;result=[]
    for row in prices:
        day=row['date'];price=D(row['close'])
        if price<=0:raise ValueError('invalid valuation price')
        debit=D(0)
        if day==payment_date:
            debit=new*k;balance-=debit;paid=True
        locked=new if paid and day<available_date else D(0)
        free=old+(new if paid and day>=available_date else D(0))
        # Cost until ex-date, then mark pending rights to the raw market price.
        pending_value=locked*(price if day>=ex_date else k)
        nav=balance+free*price+pending_value
        result.append({'date':day,'cash':str(balance),'subscription_debit':str(debit),
            'tradable_shares':str(free),'locked_shares':str(locked),'pending_value':str(pending_value),
            'raw_close':str(price),'nav':str(nav),'suspended':bool(row.get('suspended',False))})
    return result
