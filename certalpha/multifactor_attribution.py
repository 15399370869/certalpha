"""Exact-calendar index references and additive same-fill cost attribution."""
import numpy as np
import pandas as pd
from .trade_journal import validate_journal


def index_reference(frame, initial_date, execution_dates):
    dates=pd.DatetimeIndex([pd.Timestamp(initial_date)]+list(pd.to_datetime(execution_dates)))
    f=frame.copy(); f.index=pd.to_datetime(f.index)
    if f.index.has_duplicates or not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError('Duplicate or invalid benchmark calendar')
    f=f.reindex(dates)
    values=f[['open','close']].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values<=0).any():
        raise ValueError('Missing index date/price; no forward-fill or inner join allowed')
    equity=f['close']/f.iloc[0]['close']
    # Investment starts at next execution open, matching strategy signal timing.
    equity.iloc[0]=1.;equity.iloc[1:]=f['close'].iloc[1:]/f['open'].iloc[1]
    return equity


def cost_attribution(result,cost_model):
    j=result['trade_journal'];validate_journal(j)
    init=j['initial_cash_cents']; trades=j['trades']
    commissions=sum(t['commission_cents'] for t in trades)
    stamp=sum(t['stamp_tax_cents'] for t in trades)
    impact=sum(t['impact_cents'] for t in trades)
    nonimpact=sum(t['slippage_cents'] for t in trades)
    price_effect=sum(t['fill_qty']*(t['fill_price_cents']-t['ref_price_cents'])*(1 if t['side']=='BUY' else -1) for t in trades)
    if price_effect!=nonimpact+impact:raise ValueError('Fill price and cost attribution disagree')
    denom=cost_model['half_spread_bps_per_edge']+cost_model['residual_slippage_bps_per_edge']
    spread=round(nonimpact*cost_model['half_spread_bps_per_edge']/denom) if denom else 0
    residual=nonimpact-spread
    costs={'commission':commissions,'stamp_tax':stamp,'spread':spread,'residual_slippage':residual,'impact':impact}
    total=sum(costs.values());net=j['daily'][-1]['equity_cents']/init-1
    if abs(total/100-result['cost_detail']['total_cny'])>0.000001:
        raise ValueError('Cost ledger and reported total disagree')
    gross_same_fills=net+total/init
    if abs(gross_same_fills-result['summary']['gross_return'])>1e-12:
        raise ValueError('Gross/net cost bridge does not close')
    buy=sum(t['fill_qty']*t['ref_price_cents'] for t in trades if t['side']=='BUY')
    sell=sum(t['fill_qty']*t['ref_price_cents'] for t in trades if t['side']=='SELL')
    turnover=(buy+sell)/init
    if abs(turnover-result['summary']['turnover'])>1e-12:raise ValueError('Turnover mismatch')
    return {'net_return':net,'same_fills_gross_return':gross_same_fills,'cost_drag':total/init,
        'fees_cny':{k:v/100 for k,v in costs.items()},'fees_fraction_initial':{k:v/init for k,v in costs.items()},
        'buy_notional_cny':buy/100,'sell_notional_cny':sell/100,'two_sided_turnover_on_initial':turnover,
        'cost_bps_per_reference_notional':total/(buy+sell)*1e4 if buy+sell else None,
        'fill_count':len(trades),'commission_stamp_are_explicit_cash_fees':True,
        'spread_residual_split':'protocol ratio allocation of nonimpact price effect, not observed bid-ask attribution',
        'gross_scope':'Same realised fills, quantities and positions, costs added back as idle cash; not a new zero-cost optimal simulation.'}
