"""Inspectable simulated fills, daily cash/positions and reconciled net returns.

Amounts are integer CNY cents. Hashes detect changes, not market authenticity.
Slippage/impact are embedded in fill prices and must not be deducted twice.
"""
from __future__ import annotations

import csv
import io
from datetime import date
from .evaluation_protocol import content_hash
from .execution_schema import _encode


def _tables(journal):
    cash = journal['initial_cash_cents']
    equity = cash
    positions = {}
    receivables = {}
    rights_pending = {}
    daily, trades, orders, holdings, actions = [], [], [], [], []
    previous_date = date.fromisoformat(journal['initial_date'])
    for day in journal['days']:
        d = day['exec_date']
        current_date = date.fromisoformat(d)
        if current_date <= previous_date or date.fromisoformat(day['signal_date']) >= current_date:
            raise ValueError('交易日期未递增或信号晚于执行')
        previous_date = current_date
        cashrow = day['cash_row']
        if cashrow['date'] != d or cashrow['rounding_diff_cents'] != 0:
            raise ValueError('现金日期或舍入差非法')
        if cashrow['begin_cents'] != cash:
            raise ValueError('期初现金不连续')
        ca_cash = 0
        for a in day.get('corp_actions_applied') or []:
            code, kind = a['instrument'], a['kind']
            ca_cash += a.get('cash_cents', 0)
            if kind in ('SPLIT', 'SHARE_CREDIT', 'RIGHTS_CREDIT'):
                positions[code] = a['qty']
            elif kind == 'DELISTING_WRITEOFF':
                positions.pop(code, None)
            elif kind not in ('CASH_DIVIDEND', 'CASH_PAYMENT', 'TAX_DEBIT', 'RIGHTS_DEBIT'):
                raise ValueError('未知公司行动')
            actions.append({'date': d, **a})
        cash += ca_cash
        fees = {f['order_id']: f for f in day['fees']}
        if len(fees) != len(day['fees']):
            raise ValueError('费用记录重复')
        fills = day['fills']
        if len({f['order_id'] for f in fills}) != len(fills) or set(fees) != {f['order_id'] for f in fills}:
            raise ValueError('成交与费用不一一对应')
        commission = stamp = buy = sell = 0
        for f in fills:
            fee = fees[f['order_id']]
            for key in ('instrument', 'side', 'exec_date'):
                if fee[key] != f[key]:
                    raise ValueError('成交与费用身份不符')
            qty, px = f['fill_qty'], f['fill_price_cents']
            if type(qty) is not int or qty <= 0 or type(px) is not int or px <= 0 or f['exec_date'] != d:
                raise ValueError('成交数量、价格或日期非法')
            notional = qty * px
            if fee['notional_cents'] != notional:
                raise ValueError('成交金额与费用基数不符')
            c, s = fee['commission_cents'], fee['stamp_tax_cents']
            if any(type(v) is not int or v < 0 for v in (c, s)):
                raise ValueError('费用非法')
            code = f['instrument']
            if f['side'] == 'BUY':
                if s:
                    raise ValueError('买入印花税应为零')
                positions[code] = positions.get(code, 0) + qty
                cash -= notional
                buy += notional
            elif f['side'] == 'SELL':
                positions[code] = positions.get(code, 0) - qty
                cash += notional
                sell += notional
            else:
                raise ValueError('未知交易方向')
            cash -= c + s
            commission += c
            stamp += s
            trades.append({'date': d, **f, 'notional_cents': notional,
                           'commission_cents': c, 'stamp_tax_cents': s})
        positions = {k: v for k, v in positions.items() if v}
        if any(v < 0 for v in positions.values()) or positions != {k: v for k, v in day['positions_end'].items() if v}:
            raise ValueError('持仓不守恒')
        for key, value in [('sell_proceeds_cents', sell), ('buy_cost_cents', buy),
                           ('commission_cents', commission), ('stamp_tax_cents', stamp),
                           ('corp_actions_cents', ca_cash), ('end_cents', cash)]:
            if cashrow[key] != value:
                raise ValueError(f'现金明细不守恒: {key}')
        if cash < 0:
            raise ValueError('现金为负')
        marks = journal['valuation_prices'][d]
        market = 0
        for code, qty in positions.items():
            px = marks[code]
            if type(px) is not int or px <= 0:
                raise ValueError('持仓估值价格非法')
            value = qty * px
            market += value
            basis = day['cost_basis_end'][code]
            holdings.append({'date': d, 'instrument': code, 'quantity': qty,
                             'close_price_cents': px, 'market_value_cents': value,
                             'cost_basis_cents': basis, 'unrealized_pnl_cents': value - basis,
                             'stale_mark': code in journal.get('stale_marks', {}).get(d, [])})
        settlement = journal.get('settlement', {}).get(d, {})
        if 'settlement' in journal:
            for r in settlement.get('created_receivables', []):
                if r['event_id'] in receivables or type(r['cash_cents']) is not int or r['cash_cents'] <= 0:
                    raise ValueError('应收股息重复或金额非法')
                receivables[r['event_id']] = r
            payments = {a['source_ref']: a['cash_cents'] for a in day.get('corp_actions_applied', [])
                        if a['kind'] == 'CASH_PAYMENT'}
            if len(payments) != len(settlement.get('paid_receivables', [])):
                raise ValueError('到账流水与应收结算不符')
            for r in settlement.get('paid_receivables', []):
                if receivables.pop(r['event_id'], None) != r or r['pay_date'] > d or payments.get(r['event_id']) != r['cash_cents']:
                    raise ValueError('股息提前到账或金额不符')
            if list(receivables.values()) != settlement.get('receivables', []):
                raise ValueError('应收股息跨日不连续')
            locked = {}
            for r in settlement.get('locked_shares', []):
                locked[r['instrument']] = locked.get(r['instrument'], 0) + r['quantity']
            if any(q < 0 or q > positions.get(c, 0) for c, q in locked.items()):
                raise ValueError('锁定库存超过实际持仓')
        receivable = settlement.get('receivable_cents', 0)
        if type(receivable) is not int or receivable < 0 or receivable != sum(
                r['cash_cents'] for r in settlement.get('receivables', [])):
            raise ValueError('应收股息不守恒')
        from .rights_settlement import reconcile_rights
        rights_value = reconcile_rights(rights_pending, settlement.get('rights', {}), day, d)
        sellable = settlement.get('sellable_at_open')
        if sellable is not None:
            sold = {}
            for f in fills:
                if f['side'] == 'SELL': sold[f['instrument']] = sold.get(f['instrument'], 0) + f['fill_qty']
            if any(q > sellable.get(c, 0) for c, q in sold.items()): raise ValueError('sell exceeds settled inventory')
        end = cash + market + receivable + rights_value
        if equity <= 0:
            raise ValueError('期初资产非正，不能计算收益率')
        daily.append({'date': d, 'begin_equity_cents': equity, 'equity_cents': end,
                      'cash_cents': cash, 'market_value_cents': market,
                      'net_pnl_cents': end - equity, 'net_return': end / equity - 1,
                      'buy_notional_cents': buy, 'sell_notional_cents': sell,
                      'commission_cents': commission, 'stamp_tax_cents': stamp,
                      'corporate_action_cash_cents': ca_cash, 'fill_count': len(fills)})
        if 'settlement' in journal:
            daily[-1]['receivable_cents'] = receivable
            daily[-1]['pending_rights_value_cents'] = rights_value
        equity = end
        orders.extend({'date': d, **o} for o in day['orders'])
    return {'daily': daily, 'trades': trades, 'orders': orders, 'positions': holdings, 'actions': actions}


def build_journal(days, *, initial_cash_cents, initial_date, valuation_prices,
                  identity, stale_marks=None, settlement=None):
    journal = {'schema': 'certalpha.trade-journal/v1', 'currency': 'CNY',
               'complete': True,
               'amount_unit': 'integer cents', 'return_kind': 'long_only_simulated_net',
               'initial_cash_cents': initial_cash_cents, 'initial_date': initial_date,
               'identity': identity, 'days': _encode(days), 'valuation_prices': valuation_prices,
               'stale_marks': stale_marks or {},
               'execution_evidence': 'daily_proxy_not_opening_certified'}
    if settlement is not None:
        journal['settlement'] = settlement
    journal.update(_tables(journal))
    journal['dates'] = [r['date'] for r in journal['daily']]
    journal['sha256'] = content_hash(journal)
    validate_journal(journal)
    return journal


def validate_journal(journal):
    if journal.get('schema') != 'certalpha.trade-journal/v1':
        raise ValueError('不支持的交易账本版本')
    if journal.get('return_kind') != 'long_only_simulated_net':
        raise ValueError('本版账本仅验证多头现金股票账户，不能改名为多空收益证据')
    body = {k: v for k, v in journal.items() if k != 'sha256'}
    if journal.get('sha256') != content_hash(body):
        raise ValueError('交易账本指纹不符')
    if type(journal['initial_cash_cents']) is not int or journal['initial_cash_cents'] <= 0:
        raise ValueError('初始资金非法')
    tables = _tables(journal)
    if any(journal.get(k) != v for k, v in tables.items()):
        raise ValueError('导出表与底层交易重放不一致')
    if journal['dates'] != [r['date'] for r in tables['daily']]:
        raise ValueError('日期索引不一致')
    return [r['net_return'] for r in tables['daily']]


def export_csv(journal, table='daily'):
    validate_journal(journal)
    if table not in ('daily', 'trades', 'orders', 'positions', 'actions'):
        raise ValueError('未知导出表')
    rows = journal[table]
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ['date']
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        # Prevent spreadsheet formula injection; preserve leading-zero stock codes.
        writer.writerow({k: ("'" + str(v) if isinstance(v, str) and
                              (k == 'instrument' or v.startswith(('=', '+', '-', '@', '\t', '\r'))) else v)
                         for k, v in row.items()})
    return out.getvalue().encode('utf-8-sig')
