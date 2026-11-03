"""Cost provenance for search. Ledger costs are simulated, not broker fills."""
import math
from .trade_journal import validate_journal
from .evaluation_protocol import content_hash

CONTRACT = dict(version='cost-provenance/v1',ledger_basis='fees_plus_signed_fill_price_effect_over_initial_capital',
    early_modes=['early_exploration','exploratory_mine_only'],strict_fallback=False,
    unknown_scalar_is_not_evidence=True,unfilled_opportunity_cost='not_estimated')

def number(x):
    return float(x) if type(x) in (int,float) and math.isfinite(x) else None

def ledger_cost(journal):
    validate_journal(journal)
    if journal.get('complete') is not True or not journal.get('dates'):raise ValueError('Incomplete cost journal')
    fees=sum(d['commission_cents']+d['stamp_tax_cents'] for d in journal['daily'])
    orders={(o['date'],o['order_id']):o for o in journal['orders']}
    effect=0
    for f in journal['trades']:
        px,ref,qty=f['fill_price_cents'],f['ref_price_cents'],f['fill_qty']
        if type(ref) is not int or ref<=0:raise ValueError('Missing execution reference price')
        order=orders.get((f['date'],f['order_id']))
        if not order or order['ref_price_cents']!=ref:raise ValueError('Fill reference differs from order')
        signed=(px-ref)*qty*(1 if f['side']=='BUY' else -1)
        if f['slippage_cents']+f['impact_cents']!=signed:raise ValueError('Execution friction attribution does not reconcile')
        effect+=signed
    capital=journal['initial_cash_cents']
    turnover=sum(d['buy_notional_cents']+d['sell_notional_cents'] for d in journal['daily'])/capital
    # Use last state per order: outstanding rows can recur on several days.
    terminal={o['order_id']:o for o in journal['orders']}
    return dict(source='ledger_verified',amount_bps=(fees+effect)/capital*10000,
        explicit_fee_bps=fees/capital*10000,fill_price_effect_bps=effect/capital*10000,
        unit='bps_of_initial_capital_over_entire_window',turnover=turnover,
        denominator_cents=capital,start=journal['dates'][0],end=journal['dates'][-1],
        journal_hash=journal['sha256'],execution_identity=journal['identity'],
        unfilled_quantity=sum(o.get('outstanding_qty',0)+o.get('cancelled_qty',0) for o in terminal.values()),
        unfilled_opportunity_cost=None,already_embedded_in_net_returns=True,
        boundary='simulated executed costs; never subtract these again from net returns')

def resolve_cost(record,context,default_rate):
    unknown=lambda why:dict(source='unknown',amount_bps=None,reason=why)
    journal=record.get('trade_journal')
    if journal is not None:
        try:
            result=ledger_cost(journal)
            if context.get('trading_design') is not None and journal['identity'].get('trading_design_hash') != content_hash(context['trading_design']):return unknown('trading_design_not_bound_to_journal')
            expected=context.get('expected_execution_identity')
            if expected is not None and expected!=journal['identity']:return unknown('execution_identity_mismatch')
            claimed=number((record.get('metrics') or {}).get('total_cost_bps'))
            if claimed is not None and abs(claimed-result['amount_bps'])>1e-8:return unknown('claimed_cost_differs_from_ledger')
            return result
        except (ValueError,KeyError,TypeError) as exc:return unknown('invalid_ledger:'+str(exc))
    strict=bool(context.get('preregistered_v2_campaign')) or str(context.get('mode','')).startswith('formal') or context.get('stage') in {'refine','select','confirm','precision_screen'} or record.get('stage') in {'refine','select','confirm','precision_screen'}
    if strict or context.get('mode') not in CONTRACT['early_modes']:return unknown('verified_ledger_required')
    turnover=number((record.get('metrics') or {}).get('turnover'))
    rate=number(context.get('round_trip_cost_bps',default_rate))
    if turnover is None or rate is None or min(turnover,rate)<0:return unknown('invalid_estimation_inputs')
    return dict(source='estimated',amount_bps=turnover*rate,turnover_proxy=turnover,round_trip_cost_bps=rate,
        rate_source='context' if 'round_trip_cost_bps' in context else 'registered_legacy_default',
        unit='turnover_proxy_times_round_trip_bps',window=context.get('date_range'),
        ignored_unverified_scalar=(record.get('metrics') or {}).get('total_cost_bps'),
        boundary='early screening proxy only; not comparable to ledger cost without matching turnover denominator')

def contract_hash():return content_hash(CONTRACT)
