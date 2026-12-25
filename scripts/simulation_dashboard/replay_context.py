"""Join only validated, same-account replay observations. No live data or model calls."""
from collections import Counter, defaultdict
import io

import pandas as pd

from stock_names import with_stock_names


def daily_sources(journal):
    """End minus prior market value, plus net sale proceeds, dividends and changes in receivables."""
    values = defaultdict(dict)
    flows = defaultdict(Counter)
    for p in journal['positions']:
        values[p['date']][p['instrument']] = p['market_value_cents']
    for t in journal['trades']:
        signed = t['notional_cents'] * (1 if t['side']=='SELL' else -1)
        flows[t['exec_date']][t['instrument']] += signed - t['commission_cents'] - t['stamp_tax_cents']
    for a in journal['actions']:
        flows[a['date']][a['instrument']] += a.get('cash_cents',0)
    previous, pending = {}, 0
    for d in journal['daily']:
        date = d['date']
        pnl = flows[date]
        pnl.update(values[date])
        pnl.subtract(previous)
        rights = d.get('receivable_cents',0) + d.get('pending_rights_value_cents',0)
        yield dict(sorted(pnl.items(),key=lambda pair:pair[1])), rights-pending
        previous, pending = values[date], rights


def build_context(data, account, journal, ranks, inputs):
    if not account or data.get('journal_hashes', {}).get(account) != journal['sha256']:
        raise ValueError('所选因子与账本指纹不一致')
    ledger = journal['daily']
    continuous = data['entry'].get('continuous_journals')
    initial = journal['initial_cash_cents']
    if continuous:
        if (journal['initial_date'] != data['signal_day'] or
                [d['date'] for d in ledger] != list(data['equity_history']) or
                ledger[-1]['date'] != data['overview_day']):
            raise ValueError('账本与估值日期不一致')
        if (round(data['execution']['capital_cny'] * 100) != initial or
                any(round(data['equity_history'][d['date']][account] * 100) != d['equity_cents'] for d in ledger)):
            raise ValueError('账本与逐日权益不一致')
    factor = next((f for f in data['contract'].get('factors', []) if f['id'] == account), {})
    market = {}
    if 'market' in inputs:  # Already checked by relative_metrics for dates, uniqueness and finite values.
        market = pd.read_csv(io.BytesIO(inputs['market']), dtype={'date':str}).set_index('date')['benchmark_return'].astype(float).to_dict()
    orders = {(o['order_id'], o['exec_date']): o for o in journal['orders']}
    targets = {(day['signal_date'], t['instrument']): t.get('rank')
               for day in journal.get('days', []) for t in day['targets']}
    fills = []
    for t in journal['trades']:
        o = orders.get((t['order_id'], t['exec_date']))
        if not o or (o['instrument'],o['side']) != (t['instrument'],t['side']) or t['fill_qty'] <= 0:
            raise ValueError('成交与当日订单不匹配')
        row = {k:t[k] for k in ('instrument','exec_date','side','fill_qty','fill_price_cents','notional_cents',
                                 'commission_cents','stamp_tax_cents','impact_cents','slippage_cents')}
        row.update(signal_date=o['signal_date'], rank=targets.get((o['signal_date'],t['instrument'])),
                   close_cents=None if t['instrument'] in journal.get('stale_marks',{}).get(t['exec_date'],[])
                   else journal['valuation_prices'].get(t['exec_date'],{}).get(t['instrument']))
        fills.append(row)
    if fills:
        try:
            names = with_stock_names(pd.DataFrame(fills), data['entry']['root'], 'exec_date')['stock_name']
        except (OSError, KeyError, ValueError, TypeError):
            names = ['简称未收录'] * len(fills)
        for t, name in zip(fills, names):
            t['name'] = name
    counts = Counter(t['exec_date'] for t in fills)
    previous = initial
    daily = []
    for d, (sources, rights) in zip(ledger, daily_sources(journal)):
        date = d['date']
        if sum(sources.values())+rights != d['equity_cents']-previous:
            raise ValueError('逐日个股损益与账户权益变动不一致')
        daily.append(dict(date=date, portfolio=d['equity_cents']/previous-1, benchmark=market.get(date),
                          fills=counts[date], pnl_cents=d['equity_cents']-previous,
                          stock_pnl_cents=sources, rights_change_cents=rights))
        previous = d['equity_cents']
    end = daily[-1]['date']
    holdings = {p['instrument']:p['quantity'] for p in journal['positions'] if p['date']==end}
    names = {t['instrument']:t['name'] for t in fills}
    stocks = [dict(instrument=k, name=names.get(k,'简称未收录'), contribution=v, quantity=holdings.get(k,0))
              for k,v in ranks]
    return dict(expression=factor.get('expression'), direction=factor.get('direction'), daily=daily,
                fills=fills, stocks=stocks, initial_cash_cents=initial, total_fills=len(fills))


def evidence_facts(context, scope, fact):
    daily, fills = context['daily'], context['fills']
    end = daily[-1]['date']
    start = daily[0]['date']
    formula = context['expression'] or '未收录'
    direction = {1:'高分优先',-1:'低分优先'}.get(context['direction'],'方向未核对')
    yield fact('factor_rule','冻结公式与选股方向',f"{formula} · {direction}",scope['signal_day'],['contract'])
    summary = (f"{start} 至 {end}，{len(fills)} 笔模拟成交，涉及 {len(set(t['instrument'] for t in fills))} 只股票。"
               '仅有日级记录，无法确定盘中成交时刻。')
    yield fact('fill_summary','成交范围',summary,end,['journal'])
    for prefix, rows in [('gain',context['stocks']),('loss',reversed(context['stocks']))]:
        stock = next((s for s in rows if (s['contribution']>0 if prefix=='gain' else s['contribution']<0)),None)
        if not stock:
            continue
        code = stock['instrument']
        trades = [t for t in fills if t['instrument']==code]
        parts = []
        for t in trades[:1] + (trades[-1:] if len(trades)>1 else []):
            rank = f"（排名第 {t['rank']}）" if t['rank'] else ''
            side = '买入' if t['side']=='BUY' else '卖出'
            parts.append(f"{t['signal_date']} 发出信号{rank}，{t['exec_date']} 以 {t['fill_price_cents']/100:.2f} 元{side} {t['fill_qty']} 股")
        if len(trades)>2:
            parts.insert(1,f'中间另有 {len(trades)-2} 笔成交')
        text = f"{stock['name']}（{code}），" + ('，'.join(parts) if parts else '区间无成交')
        text += f"，期末持有 {stock['quantity']} 股"
        yield fact('trade_'+prefix,'最大正贡献股交易' if prefix=='gain' else '最大拖累股交易',text,end,['journal'])
    fees = [sum(t[k] for t in fills)/100 for k in ('commission_cents','stamp_tax_cents','slippage_cents','impact_cents')]
    text = '、'.join(f'{name} {v:,.2f} 元' for name,v in zip(['佣金','印花税','滑点','冲击成本'],fees))
    turnover = sum(t['notional_cents'] for t in fills)/context['initial_cash_cents']
    yield fact('frictions','成交金额与成本',f'买卖总额为初始资金的 {turnover:.2f} 倍，{text}',end,['journal'])
    buys = [t for t in fills if t['side']=='BUY']
    marked = [t for t in buys if t['close_cents'] and t['close_cents']>0]
    if marked:
        pnl = sum((t['close_cents']-t['fill_price_cents'])*t['fill_qty'] for t in marked)
        ratio = pnl/sum(t['notional_cents'] for t in marked)
        text = (f"有当日估值的 {len(marked)}/{len(buys)} 笔买入中，"
                f"{sum(t['close_cents']<t['fill_price_cents'] for t in marked)} 笔收盘估值低于成交价，"
                f"按买入金额加权变动 {ratio:+.2%}")
        yield fact('buy_close','买入至当日收盘估值',text,end,['journal'])
    if scope.get('benchmark'):
        up = sum(t['benchmark']>0 for t in daily)
        down = sum(t['benchmark']<0 for t in daily)
        worst = min(daily,key=lambda t:t['portfolio']-t['benchmark'])
        text = (f"{scope['benchmark']} 在 {len(daily)} 天中上涨 {up} 天、下跌 {down} 天、持平 {len(daily)-up-down} 天。"
                f"相对表现最弱的 {worst['date']}，账户 {worst['portfolio']:+.2%}，基准 {worst['benchmark']:+.2%}，"
                f"当日成交 {worst['fills']} 笔")
        yield fact('market_path','同期市场与账户',text,end,['journal','attribution_input'])
        backdrop = scope.get('benchmark_source',{}).get('backdrop',[])
        if backdrop:
            values = [r['name'] + (f" {r['cumulative']:+.2%}" if r['available'] else ' 缺少可核验行情') for r in backdrop]
            yield fact('index_returns','同期指数价格涨跌','、'.join(values),end,['attribution_input'])
    else:
        worst = min(daily,key=lambda t:t['portfolio'])
    sources = worst['stock_pnl_cents']
    negatives = [k for k in sources if sources[k]<0]
    names = {t['instrument']:t['name'] for t in fills if t['exec_date']<=worst['date']}
    text = (f"{worst['date']} 账户损益 {worst['pnl_cents']/100:+,.2f} 元，"
            f"{len(negatives)} 只股票产生负贡献")
    if negatives:
        text += '，主要拖累为'+'、'.join(f"{names.get(k,'')}（{k}）{sources[k]/100:+,.2f} 元" for k in negatives[:3])
    if worst['rights_change_cents']:
        text += f"，另有未到账权益变动 {worst['rights_change_cents']/100:+,.2f} 元"
    if not worst['fills']:
        text += '。当天没有成交，损益来自已有持仓估值或权益变化'
    refs = ['journal','attribution_input'] if scope.get('benchmark') else ['journal']
    yield fact('day_pnl','相对表现最弱日损益' if scope.get('benchmark') else '账户表现最弱日损益',
               text,worst['date'],refs)


def model_context(context, limit=500):
    """Columnar, bounded model input. Keep both ends of the timeline and disclose truncation."""
    rows = context['fills']
    cols = ['signal_date','exec_date','instrument','name','rank','side','fill_qty','fill_price_cents',
            'commission_cents','stamp_tax_cents','slippage_cents','impact_cents','close_cents']
    if limit < 2:
        raise ValueError('成交摘要至少保留首尾两笔')
    if len(rows)>limit:
        rows = rows[:limit//2] + rows[-(limit-limit//2):]
    daily = []
    for day in context['daily']:
        values = day['stock_pnl_cents']
        daily.append({**{k:v for k,v in day.items() if k!='stock_pnl_cents'},
                      'largest_moves_cents':dict(sorted(values.items(),key=lambda p:-abs(p[1]))[:3])})
    return dict(total_fills=context['total_fills'], omitted_fills=context['total_fills']-len(rows),
                fill_columns=cols, fills=[[t[k] for k in cols] for t in rows],
                daily=daily, stocks=context['stocks'], expression=context['expression'],
                direction=context['direction'])


def markdown_tables(context):
    yield '\n## 逐日盈亏与同期市场\n'
    yield '|日期|账户收益|基准收益|账户盈亏（元）|成交笔数|'
    yield '|---|---:|---:|---:|---:|'
    for d in context['daily']:
        market = '未指定' if d['benchmark'] is None else f"{d['benchmark']:+.2%}"
        yield f"|{d['date']}|{d['portfolio']:+.2%}|{market}|{d['pnl_cents']/100:+,.2f}|{d['fills']}|"
    yield '\n## 个股对初始资金的贡献\n'
    yield '|证券代码|简称（最近成交日）|贡献（百分点）|期末股数|'
    yield '|---|---|---:|---:|'
    for s in context['stocks']:
        yield f"|{s['instrument']}|{s['name']}|{s['contribution']*100:+.4f}|{s['quantity']}|"
    yield '\n## 模拟成交明细\n'
    yield '金额单位为元。滑点和冲击已计入成交价。\n'
    yield '|信号日|成交日|代码|简称|目标排名|方向|股数|成交价|成交额|佣金|印花税|滑点|冲击|'
    yield '|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|'
    for t in context['fills']:
        values = [t['signal_date'], t['exec_date'], t['instrument'], t['name'], str(t['rank'] or '—'),
                  '买入' if t['side']=='BUY' else '卖出', str(t['fill_qty'])]
        values.extend(f'{t[k]/100:.2f}' for k in ('fill_price_cents','notional_cents','commission_cents',
                                                   'stamp_tax_cents','slippage_cents','impact_cents'))
        yield '|'+'|'.join(values)+'|'
