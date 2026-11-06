"""Fractional adjusted-unit research ledger; no production execution admission."""
import numpy as np


def replay(dates, stocks, scores, opening, closing, tradable, suspended, delisted,
           *, cost_bps=20., top_k=20, capital=1_000_000., detail=True,otc_evidence=None):
    n,m=closing.shape
    if any(a.shape!=(n,m) for a in (scores,opening,tradable,suspended,delisted)) or n!=len(dates) or m!=len(stocks):
        raise ValueError('ledger axes mismatch')
    cash=float(capital);q=np.zeros(m);marks=np.full(m,np.nan);days=[];fills=[];positions=[];blocked=[]
    targets=np.zeros(m);fees_total=0.;turn=[];unknown=[];max_error=0.;prior_equity_known=True
    otc={(r['date'],r['stock']):r for r in (otc_evidence or [])}
    if len(otc)!=len(otc_evidence or []):raise ValueError('duplicate OTC daily evidence')
    for t,day in enumerate(dates):
        # Targets are formed from the previous close, including its marked NAV.
        pre_marks=marks.copy();held=q>1e-10
        decision_known=prior_equity_known
        if t and decision_known:
            valid=np.flatnonzero(np.isfinite(scores[t-1]))
            chosen=valid[np.argsort(-scores[t-1,valid],kind='stable')[:top_k]]
            nav_signal=cash+float(np.sum(q[held]*marks[held]))
            targets[:]=0.
            targets[chosen]=nav_signal/top_k
        open_mark=np.where(np.isfinite(opening[t])&(opening[t]>0),opening[t],marks)
        if np.any(held&~np.isfinite(open_mark)): raise ValueError('unpriced prior holding')
        before=cash+float(np.sum(q[held]*open_mark[held]))
        desired=np.zeros(m)
        executable=tradable[t]&np.isfinite(opening[t])&(opening[t]>0)&~delisted[t]
        desired[executable]=targets[executable]/opening[t,executable]
        delta=np.where(executable,desired-q,0.) if t and decision_known else np.zeros(m)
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
        valid_close=np.isfinite(closing[t])&(closing[t]>0)&~delisted[t]
        unknown_today=held&~valid_close&(~suspended[t]|delisted[t])
        for j in np.flatnonzero(unknown_today):
            unknown.append(dict(date=str(day),stock=stocks[j],reason='DELISTED_WITHOUT_SETTLEMENT' if delisted[t,j] else 'UNEXPLAINED_HELD_VALUATION_GAP'))
        # Internal last marks are only retained for arithmetic reconciliation.
        # They never become published OTC prices/NAV or sizing inputs while unknown.
        marks=np.where(valid_close,closing[t],pre_marks)
        if np.any(held&~np.isfinite(marks)):raise ValueError('missing initial holding mark')
        nav=cash+float(np.sum(q[held]*marks[held]));fees_total+=fees
        prior_equity_known=not bool(unknown_today.any())
        turn.append(traded/before if before else 0.)
        days.append(dict(date=str(day),cash=cash,holdings_value=nav-cash if prior_equity_known else None,
            nav=nav if prior_equity_known else None,fees=fees,turnover=turn[-1] if decision_known else None,
            decision_status='PRIOR_EQUITY_KNOWN' if decision_known else 'BLOCKED_UNPRICED_PRIOR_EQUITY',unresolved_valuation=int(unknown_today.sum())))
        if detail:
            for j in np.flatnonzero(held):
                evidence=otc.get((str(day),stocks[j]),{}) if delisted[t,j] else {}
                positions.append(dict(date=str(day),stock=stocks[j],adjusted_units=float(q[j]),
                    mark=float(marks[j]) if not unknown_today[j] else None,value=float(q[j]*marks[j]) if not unknown_today[j] else None,
                    mark_source='OBSERVED_MAINBOARD_ADJUSTED_CLOSE' if valid_close[j] else 'CONFIRMED_SUSPENSION_CARRY' if suspended[t,j] and not delisted[t,j] else 'UNKNOWN',
                    price_evidence_state=evidence.get('evidence_state','OBSERVED_MARKET_PRICE' if valid_close[j] else 'UNKNOWN'),
                    observed_market_price=evidence.get('observed_market_price'),market_code=evidence.get('market_code',stocks[j]),
                    price_type=evidence.get('price_type','CSMAR_ADJUSTED_CLOSE' if valid_close[j] else None),
                    liquidity_quality=evidence.get('liquidity_quality'),representativeness_quality=evidence.get('representativeness_quality'),
                    observed_amount_cny=evidence.get('observed_amount_cny'),observed_volume_provider_units=evidence.get('observed_volume_provider_units'),
                    quality_flags=evidence.get('quality_flags'),price_source_sha256=evidence.get('source_response_sha256'),price_source_page=evidence.get('source_page'),
                    valuation_mapping_status=evidence.get('valuation_mapping_status'),execution_evidence=False))
    nav=np.array([capital,*[d['nav'] for d in days]],dtype=float);ret=nav[1:]/nav[:-1]-1
    complete=not unknown
    summary=dict(status='COMPLETED_RESEARCH_LEDGER' if complete else 'BLOCKED_UNRESOLVED_VALUATION',
        net_return=float(nav[-1]/capital-1) if complete else None,
        net_sharpe=float(ret.mean()/ret.std(ddof=1)*np.sqrt(252)) if complete and ret.std(ddof=1)>1e-12 else None,
        max_drawdown=float(np.min(nav/np.maximum.accumulate(nav)-1)) if complete else None,
        fees=fees_total,mean_two_way_turnover=float(np.mean(turn)) if complete else None,max_conservation_error=max_error,
        unresolved_valuation_days=len({x['date'] for x in unknown}),unresolved_valuations=unknown,
        ending_cash=cash,ending_positions=int(held.sum()),production_use_allowed=False)
    return dict(summary=summary,days=days,fills=fills,positions=positions,blocked=blocked)
