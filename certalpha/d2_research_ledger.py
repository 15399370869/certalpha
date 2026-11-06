"""Fractional adjusted-unit research ledger; no production execution admission."""
import numpy as np


def replay(dates, stocks, scores, opening, closing, tradable, suspended, delisted,
           *, cost_bps=20., top_k=20, capital=1_000_000., detail=True):
    n,m=closing.shape
    if any(a.shape!=(n,m) for a in (scores,opening,tradable,suspended,delisted)) or n!=len(dates) or m!=len(stocks):
        raise ValueError('ledger axes mismatch')
    cash=float(capital);q=np.zeros(m);marks=np.full(m,np.nan);days=[];fills=[];positions=[];blocked=[]
    targets=np.zeros(m);fees_total=0.;turn=[];unknown=[];max_error=0.
    for t,day in enumerate(dates):
        # Targets are formed from the previous close, including its marked NAV.
        pre_marks=marks.copy();held=q>1e-10
        if t:
            valid=np.flatnonzero(np.isfinite(scores[t-1]))
            chosen=valid[np.argsort(-scores[t-1,valid],kind='stable')[:top_k]]
            nav_signal=cash+float(np.sum(q[held]*marks[held]))
            targets[:]=0.
            targets[chosen]=nav_signal/top_k
        open_mark=np.where(np.isfinite(opening[t])&(opening[t]>0),opening[t],marks)
        if np.any(held&~np.isfinite(open_mark)): raise ValueError('unpriced prior holding')
        before=cash+float(np.sum(q[held]*open_mark[held]))
        desired=np.zeros(m)
        executable=tradable[t]&np.isfinite(opening[t])&(opening[t]>0)
        desired[executable]=targets[executable]/opening[t,executable]
        delta=np.where(executable,desired-q,0.) if t else np.zeros(m)
        if detail:
            for j in np.flatnonzero(~executable&((targets>0)|(q>1e-10))):
                blocked.append(dict(date=str(day),stock=stocks[j],reason='DELISTED' if delisted[t,j] else 'CONFIRMED_SUSPENSION' if suspended[t,j] else 'UNTRADEABLE_OR_PRICE_MISSING',held_units=float(q[j])))
        traded=0.;fees=0.
        for j in np.flatnonzero(delta<0):
            value=float(-delta[j]*opening[t,j]);fee=value*cost_bps/10000
            q[j]+=delta[j];cash+=value-fee;traded+=value;fees+=fee
            if detail:fills.append(dict(date=str(day),signal_date=str(dates[t-1]),stock=stocks[j],side='SELL',units=float(-delta[j]),adjusted_price=float(opening[t,j]),notional=value,fee=fee))
        buy=np.flatnonzero(delta>0);required=float(np.sum(delta[buy]*opening[t,buy]))
        scale=min(1.,max(cash,0.)/(required*(1+cost_bps/10000))) if required else 0.
        for j in buy:
            units=float(delta[j]*scale);value=units*opening[t,j];fee=value*cost_bps/10000
            q[j]+=units;cash-=value+fee;traded+=value;fees+=fee
            if detail:fills.append(dict(date=str(day),signal_date=str(dates[t-1]),stock=stocks[j],side='BUY',units=units,adjusted_price=float(opening[t,j]),notional=float(value),fee=float(fee)))
        held=q>1e-10
        after=cash+float(np.sum(q[held]*open_mark[held]))
        error=abs((before-fees)-after);max_error=max(max_error,error)
        if cash < -1e-6 or error>max(1e-6,before*1e-10): raise ValueError('ledger cash/value conservation failed')
        valid_close=np.isfinite(closing[t])&(closing[t]>0)
        unknown_today=held&~valid_close&(~suspended[t]|delisted[t])
        for j in np.flatnonzero(unknown_today):
            unknown.append(dict(date=str(day),stock=stocks[j],reason='DELISTED_WITHOUT_SETTLEMENT' if delisted[t,j] else 'UNEXPLAINED_HELD_VALUATION_GAP'))
        marks=np.where(valid_close,closing[t],pre_marks)
        if np.any(held&~np.isfinite(marks)):raise ValueError('missing initial holding mark')
        nav=cash+float(np.sum(q[held]*marks[held]));fees_total+=fees
        turn.append(traded/before if before else 0.)
        days.append(dict(date=str(day),cash=cash,holdings_value=nav-cash,nav=nav,fees=fees,turnover=turn[-1],unresolved_valuation=int(unknown_today.sum())))
        if detail:
            for j in np.flatnonzero(held):positions.append(dict(date=str(day),stock=stocks[j],adjusted_units=float(q[j]),mark=float(marks[j]),value=float(q[j]*marks[j]),mark_source='OBSERVED' if valid_close[j] else 'CONFIRMED_SUSPENSION_CARRY' if suspended[t,j] else 'UNRESOLVED_LAST_MARK'))
    nav=np.array([capital,*[d['nav'] for d in days]]);ret=nav[1:]/nav[:-1]-1
    complete=not unknown
    summary=dict(status='COMPLETED_RESEARCH_LEDGER' if complete else 'BLOCKED_UNRESOLVED_VALUATION',
        net_return=float(nav[-1]/capital-1) if complete else None,
        net_sharpe=float(ret.mean()/ret.std(ddof=1)*np.sqrt(252)) if complete and ret.std(ddof=1)>1e-12 else None,
        max_drawdown=float(np.min(nav/np.maximum.accumulate(nav)-1)) if complete else None,
        fees=fees_total,mean_two_way_turnover=float(np.mean(turn)) if complete else None,max_conservation_error=max_error,
        unresolved_valuation_days=len({x['date'] for x in unknown}),unresolved_valuations=unknown,
        ending_cash=cash,ending_positions=int(held.sum()),production_use_allowed=False)
    return dict(summary=summary,days=days,fills=fills,positions=positions,blocked=blocked)
