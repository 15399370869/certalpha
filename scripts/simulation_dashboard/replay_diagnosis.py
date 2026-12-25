"""Ex-post diagnostics only. Never feed retrospective joins into the signal engine."""
from collections import Counter,defaultdict
from datetime import datetime, date, time
from math import prod
from statistics import mean
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import pandas as pd


HORIZONS = (1,3,5,10)
TZ = ZoneInfo('Asia/Shanghai')


def avg(values):
    return float(mean(values)) if values else None


def signal_path(prices, sector, dates, start, codes, horizon):
    """Both sides enter at the same next-session open, with all intervening dates required."""
    if start+horizon > len(dates) or not prices:
        return {}
    days = list(dates[start:start+horizon])
    opened = prices['open'].loc[days[0]]
    growth = prices['close'].loc[days[0]] / opened
    if horizon>1:
        rest = prices['close'].loc[days[1:]] / prices['preclose'].loc[days[1:]]
        growth = growth * rest.prod(axis=0, min_count=horizon-1)
    returns = growth-1
    # Compare with other stocks in the same industry. Exclude every selected stock.
    outside = returns[~returns.index.isin(codes)]
    groups = outside.groupby(sector).agg(['mean','count'])
    result = {}
    for code in codes:
        value = returns.get(code)
        if pd.isna(value):
            continue
        group = sector.get(code)
        peer = None
        if pd.notna(group) and group in groups.index and groups.at[group,'count']>=2:
            peer = float(groups.at[group,'mean'])
        result[code] = dict(value=float(value), peer=peer, end=days[-1])
    return result


def signals(journal, context, sources):
    from data import REASONS
    dates = sources['dates']
    trades = defaultdict(list)
    reasons = defaultdict(set)
    for order in journal['orders']:
        if order['side']=='BUY' and order.get('reason') not in ('NONE',None):
            reasons[order['signal_date'],order['instrument']].add(REASONS.get(order['reason'],'原因待核对'))
    for index,t in enumerate(context['fills']):
        if t['side']=='BUY':
            trades[t['signal_date'],t['instrument']].append(index)
    cohorts = [day for day in journal['days'] if day['targets']]
    rows = []
    for n,day in enumerate(cohorts):
        signal, first = day['signal_date'], day['exec_date']
        i = dates.index(first)
        if sources['prior'][i] != signal:
            raise ValueError('信号日未与下一结算日对齐')
        end = dates.index(cohorts[n+1]['exec_date']) if n+1<len(cohorts) else len(dates)
        group = sources['sector'].loc[signal] if 'sector' in sources else pd.Series(dtype=object)
        size = sources['size'].loc[signal] if 'size' in sources else pd.Series(dtype=float)
        codes = [t['instrument'] for t in day['targets']]
        paths = {str(h):signal_path(sources.get('prices'),group,dates,i,codes,h) for h in HORIZONS}
        for target in sorted(day['targets'],key=lambda t:t['rank']):
            code = target['instrument']
            indices = trades[signal,code]
            fills = [context['fills'][idx] for idx in indices]
            cap = size.get(code)
            sector = group.get(code)
            opens = sources.get('prices',{})
            opening_gap = None
            if opens and code in opens['open'].columns:
                gap = opens['open'].at[first,code]/opens['preclose'].at[first,code]-1
                if pd.notna(gap):
                    opening_gap = float(gap)
            held = any(p['instrument']==code and p['date']==signal and p['quantity']>0 for p in journal['positions'])
            base = dict(signal=signal,first=first,instrument=code,rank=target['rank'],
                        opening_gap=opening_gap,already_held=held,
                        constraints=sorted(reasons[signal,code]),
                        sector=None if pd.isna(sector) else sector,cap=None if pd.isna(cap) else float(cap),
                        buy_indices=indices, buy_qty=sum(t['fill_qty'] for t in fills),
                        first_buy=fills[0]['exec_date'] if fills else None, end=dates[end-1],
                        pnl_cents=sum(d['stock_pnl_cents'].get(code,0) for d in context['daily'][i:end]),
                        outcomes={h:v[code] for h,v in paths.items() if code in v})
            rows.append(base)
    summary = []
    for h in HORIZONS:
        valid, paired, excess = [],[],[]
        for row in rows:
            r = row['outcomes'].get(str(h))
            if r:
                valid.append(r['value'])
                if r['peer'] is not None:
                    paired.append(r['value'])
                    excess.append(r['value']-r['peer'])
        mature = sum(dates.index(t['first'])+h<=len(dates) for t in rows)
        summary.append(dict(days=h,mature=mature,valid=len(valid),matched=len(paired),
                            raw=avg(valid),paired=avg(paired),excess=avg(excess)))
    # Same stocks and signal dates for every horizon. Do not infer decay from changing denominators.
    common = [r for r in rows if all(r['outcomes'].get(str(h),{}).get('peer') is not None for h in HORIZONS)]
    for stat in summary:
        pairs = [r['outcomes'][str(stat['days'])] for r in common]
        stat.update(common=len(common),common_excess=avg([v['value']-v['peer'] for v in pairs]))
    return rows,summary


def day_style(context,journal,sources):
    holdings = defaultdict(dict)
    for p in journal['positions']:
        holdings[p['date']][p['instrument']] = p['market_value_cents']
    prices = sources.get('prices')
    out = []
    for prior,day in zip(sources['prior'],context['daily']):
        when = day['date']
        held = holdings[prior]
        gross = sum(held.values())
        weights = pd.Series(held,dtype=float)/gross if gross else pd.Series(dtype=float)
        sector = sources['sector'].loc[prior] if 'sector' in sources else pd.Series(dtype=object)
        cap = sources['size'].loc[prior].dropna() if 'size' in sources else pd.Series(dtype=float)
        names = weights.groupby(sector).sum().sort_values(ascending=False)
        lead = str(names.index[0]) if len(names) else None
        small = cap.rank(pct=True).le(.2)
        row = dict(date=when,as_of=prior,opening_cents=gross,lead=lead,
                   lead_weight=float(names.iloc[0]) if lead else None,
                   sector_coverage=float(names.sum()) if gross else None,
                   size_coverage=float(weights.reindex(cap.index).sum()) if gross else None,
                   small_weight=float(weights.reindex(small[small].index).sum()) if gross and weights.index.isin(cap.index).any() else None,
                   breadth=None,market=None,industry=None,selection=None,matched=0,coverage=None,
                   contributions={},small_spread=None)
        if prices:
            returns = (prices['close'].loc[when]/prices['preclose'].loc[when]-1).dropna()
            if len(returns):
                row['breadth'] = float(returns.lt(0).mean())
                row['market'] = float(returns.mean())
            if len(cap):
                grouped = returns.groupby(small).mean()
                if len(grouped)==2:
                    row['small_spread'] = float(grouped.loc[True]-grouped.loc[False])
            # Prior holdings only. Compare with same-day unheld peers, no look-ahead in industry assignment.
            controls = returns.drop(index=weights.index,errors='ignore').groupby(sector).agg(['count','mean'])
            for code,w in weights.items():
                group = sector.get(code)
                if code not in returns or pd.isna(group) or group not in controls.index or controls.at[group,'count']<2:
                    continue
                peer = float(controls.at[group,'mean'])
                row['contributions'][code] = dict(sector=group,weight=float(w),peer=peer,
                    value=float(returns[code]),residual=float(w*(returns[code]-peer)))
            covered = list(row['contributions'].values())
            row.update(matched=len(covered),coverage=sum(c['weight'] for c in covered) if gross else None)
            if covered:
                row['industry'] = sum(c['weight']*(c['peer']-row['market']) for c in covered)
                row['selection'] = sum(c['residual'] for c in covered)
        out.append(row)
    return out


def announcements(records, rows, context):
    """Use the later of disclosure day and first local observation. No intraday ordering of fills."""
    from disclosures import classify
    signals_by_code = defaultdict(list)
    exposure = defaultdict(list)
    for row in rows:
        signals_by_code[row['instrument']].append(row['signal'])
    for day in context['daily']:
        for code in day['stock_pnl_cents']:
            exposure[code].append(day['date'])
    end = context['daily'][-1]['date']
    events = []
    rejected = 0
    for record in records:
        code = record['stock']
        if code not in signals_by_code and code not in exposure:
            continue
        try:
            seen = datetime.fromisoformat(record['first_seen'])
            published = date.fromisoformat(record['published_day'])
            link = urlsplit(record['url'])
            if not seen.tzinfo or link.scheme!='https' or link.hostname!='static.cninfo.com.cn':
                raise ValueError
        except (ValueError,TypeError,KeyError):
            rejected += 1
            continue
        local = seen.astimezone(TZ)
        if published>local.date() or local>datetime.combine(date.fromisoformat(end),time(15),TZ):
            rejected += 1
            continue
        available = local.date().isoformat()
        usable = next((s for s in signals_by_code[code] if local<=datetime.combine(date.fromisoformat(s),time(15),TZ)),None)
        # Use the next session for comparisons so a release after close cannot explain that day's move.
        reaction = next((d for d in context['daily'] if d['date']>available),None)
        prior = next((d['date'] for d in reversed(context['daily']) if d['date']<=available),None)
        on_book = (reaction is not None and code in reaction['stock_pnl_cents'] and prior in exposure[code])
        tag = ('信号前已收录' if usable else '持仓期线索' if on_book else
               '退出后收录' if exposure[code] and available>exposure[code][-1] else '无可对齐持仓')
        events.append(dict(id=record['id'],instrument=code,title=record['title'],url=record['url'],
                           category='、'.join(classify(record['title'])) or '其他',
                           published=record['published_day'],seen=local.isoformat(timespec='seconds'),tag=tag,
                           next_signal=usable,day=reaction['date'] if on_book else None,
                           pnl_cents=reaction['stock_pnl_cents'][code] if on_book else None))
    return events,rejected


def bridge(context,style):
    """Exact cents. Only explain price moves on covered opening positions."""
    fees = Counter()
    for t in context['fills']:
        fees[t['exec_date']] += sum(t[k] for k in ('commission_cents','stamp_tax_cents','slippage_cents','impact_cents'))
    totals = Counter()
    for row,day in zip(style,context['daily'],strict=True):
        if row['date']!=day['date']:
            raise ValueError('持仓归因与账本日期不一致')
        base = row['opening_cents']
        parts = dict(market=round(base*(row['market'] or 0)*(row['coverage'] or 0)),
                     sector=round(base*(row['industry'] or 0)),selection=round(base*(row['selection'] or 0)),
                     execution=-fees[day['date']])
        parts['other'] = day['pnl_cents']-sum(parts.values())
        row['parts'] = parts
        totals.update(parts)
    if sum(totals.values())!=sum(d['pnl_cents'] for d in context['daily']):
        raise ValueError('持仓归因与区间净损益不符')
    return dict(totals)


def diagnose(journal,context,sources):
    if tuple(d['date'] for d in context['daily'])!=tuple(sources['dates']):
        raise ValueError('研究资料与账本日期不一致')
    rows, horizons = signals(journal,context,sources)
    style = day_style(context,journal,sources)
    events,rejected = announcements(sources['events'],rows,context)
    parts = bridge(context,style)
    return dict(targets=rows,horizons=horizons,style=style,events=events,excluded_events=rejected,
                parts=parts,sources=sources['sources'],missing=sources['missing'])


PARTS = dict(market='市场共同涨跌',sector='行业相对市场',selection='持股相对同行',
             execution='交易成本',other='其余损益')
LIMIT = ('市场取归档中当日有有效价格的沪深股票等权收益，同行取相同申万一级且未持有的至少两只股票等权收益。'
         '仅拆期初可匹配股票，按前收盘持仓金额折算。其余损益含盘中调仓、权益变化、缺失匹配和取整等。'
         '这是事后对照，与所选指数超额、正式行业归因不可叠加。')
PATH_LIMIT = ('目标按信号次日开盘至第 N 个结算日收盘测算，后续按当日前收盘参考价链接，需全程有行情。'
              '对照组排除当轮全部目标。各目标等权，不假设能按开盘价成交，不含费用。'
              '共同样本只取四个窗口均有同业对照的股票和信号日，窗口重叠。')
EVENT_LIMIT = ('仅核对已收录的巨潮公告。按首次发现的上海时间判断是否赶在目标信号日 15 时前，'
               '观察公告收录后的下一结算日，不推断盘中先后、模型当时已读取或事件因果。')


def pct(value):
    return '缺数据' if value is None else f'{value:+.2%}'


def points(value):
    return '缺数据' if value is None else f'{value*100:+.2f} 个百分点'


def diagnosis_facts(diag,context,focus,fact):
    end = context['daily'][-1]['date']
    def item(key,name,value,day=end):
        return fact(key,name,value,day,['journal','research'])
    rows = diag['targets']
    filled = [t for t in rows if t['first_buy']]
    delayed = sum(t['first_buy']!=t['first'] for t in filled)
    carried = sum(t['already_held'] and not t['first_buy'] for t in rows)
    signal = (f"{len(set(t['signal'] for t in rows))} 轮共 {len(rows)} 个目标名额，{len(filled)} 个有买入成交，"
              f"其中 {delayed} 个延后首次买入。其余名额中 {carried} 个此前已有持仓。")
    gaps = [r['opening_gap'] for r in rows if r['opening_gap'] is not None]
    if gaps:
        signal += f'{len(gaps)} 个有行情的目标，次日开盘相对前收参考价平均变动 {pct(avg(gaps))}。'
    yield item('target_execution','从信号到实际买入',signal)
    horizons = diag['horizons']
    text = '、'.join(f"{r['days']} 日 {points(r['common_excess'])}" for r in horizons)
    path = f"四个期限均有对照的 {horizons[0]['common']} 个目标名额，相对同行的平均表现为{text}。"
    values = [r['common_excess'] for r in horizons]
    if not horizons[0]['common']:
        path = '没有同时覆盖四个期限的同业对照，无法判断选股优势是否衰减。'
    elif all(v is not None and v<0 for v in values):
        path += '首日已落后于同行，未观察到先有正优势再逐渐消失的过程。'
    elif all(v is not None for v in values) and values[0]>0 and values[-1]<values[0]:
        path += '首日有正优势，十日优势较弱。需按不同调仓批次复核是否反复出现。'
    else:
        path += '仅凭这些窗口不能确认信号衰减。'
    yield item('signal_horizons','选股优势能持续多久',path)
    total = context['initial_cash_cents']
    days = diag['style']
    n = sum(bool(r['matched']) for r in days)
    text = '，'.join(label+' '+points(diag['parts'][k]/total) for k,label in PARTS.items())
    yield item('ledger_bridge','净收益分解',f'有 {n} 日可比较期初持仓和同行。'+text+'。' if n else
               '未匹配到期初持仓和同行，无法区分市场、行业与个股影响。')
    peak = next(d for d in days if d['date']==focus)
    statement = f"{focus}，"
    if peak['breadth'] is not None:
        statement += f"可比股票中 {peak['breadth']:.2%} 下跌，等权市场 {pct(peak['market'])}。"
    if peak['lead']:
        statement += f"前收盘持仓中{peak['lead']}占比最高，为 {peak['lead_weight']:.2%}。"
    if peak['matched']:
        statement += (f"可匹配持仓占 {peak['coverage']:.2%}，行业相对市场影响 {points(peak['industry'])}，"
                      f"持股相对同行影响 {points(peak['selection'])}，均按期初股票市值计算。")
    else:
        statement += '无可比期初持仓。'
    if not peak['size_coverage']:
        statement += '该日期缺少可对齐的期初市值，不能判定小盘暴露。'
    yield item('weak_day_style','重点日期的市场和风格',statement,focus)
    if len(days)>1:
        remaining = [d for d in context['daily'] if d['date']!=focus]
        net = prod(1+d['portfolio'] for d in remaining)-1
        sensitivity = f'仅从收益序列剔除 {focus}，其余日期复合收益为 {pct(net)}'
        if all(d['benchmark'] is not None for d in remaining):
            sensitivity += f"，同期相对基准为 {points(net-(prod(1+d['benchmark'] for d in remaining)-1))}"
        sensitivity += '。这只衡量单日影响，没有重新模拟交易，无法判定冲击是否偶然。'
        yield item('day_sensitivity','是否由单日主导',sensitivity)
    active = [d for d in days if d['opening_cents']]
    covered = [d for d in active if d['size_coverage']]
    size = (f"有期初持仓的 {len(active)} 天中，{len(covered)} 天有可用流通市值。"
            '市值按期初日期精确匹配，行业按生效日匹配，供应商当时的交付版本未核验。')
    if covered:
        size += f"有数据日，流通市值最低两成股票平均占期初持仓 {avg([d['small_weight'] for d in covered]):.2%}。"
    yield item('style_coverage','规模数据覆盖',size)
    events = diag['events']
    early = sum(bool(t['next_signal']) for t in events)
    relevant = [t for t in events if t['day']]
    news = (f"相关股票共关联 {len(events)} 条公告，{early} 条在对应目标信号前已收录，"
            f"{len(relevant)} 条可核对次日持仓损益。两组可重叠。退出后收录的公告不解释之前的交易。"
            '公告与价格同时变化不能证明因果。')
    worst = next(r for r in context['daily'] if r['date']==focus)
    ranked = sorted(worst['stock_pnl_cents'].items(),key=lambda x:x[1])
    for code,loss in ranked:
        if loss>=0:
            break
        before = [e for e in events if e['instrument']==code and e['next_signal'] and e['next_signal']<focus
                  and any(r['instrument']==code and r['signal']==e['next_signal'] and r['first']<=focus<=r['end'] for r in rows)]
        if before:
            e = max(before,key=lambda e:e['seen'])
            news += (f"例如 {code} 的{e['category']}公告（{e['id']}）于 {e['seen'][:16].replace('T',' ')} 收录，"
                     f"早于 {e['next_signal']} 收盘信号。该股在 {focus} 的损益为 {loss/100:+,.2f} 元。")
            break
    yield item('event_timing','事件时间边界',news)


def diagnosis_prompt(diag):
    """No raw document text, links or paths. All targets, including those with zero purchases."""
    return dict(horizons=diag['horizons'],pnl_cents=diag['parts'],
                target_fields=['signal','rank','instrument','first_buy','sector','pnl_cents_in_rebalance_window'],
                targets=[[t[k] for k in ('signal','rank','instrument','first_buy','sector','pnl_cents')] for t in diag['targets']],
                style=[{k:v for k,v in d.items() if k!='contributions'} for d in diag['style']],
                events=[{k:v for k,v in e.items() if k not in ('url','title')} for e in diag['events']
                        if e['day'] or e['next_signal']],missing=diag['missing'])


def markdown_diagnosis(diag,context):
    yield '\n## 期初持仓与净收益对账\n'
    yield LIMIT+'\n'
    yield '|项目|金额（元）|对初始资金贡献|'
    yield '|---|---:|---:|'
    for k,label in PARTS.items():
        v = diag['parts'][k]
        yield f"|{label}|{v/100:+,.2f}|{points(v/context['initial_cash_cents'])}|"
    yield f"|合计|{sum(diag['parts'].values())/100:+,.2f}|{pct(sum(diag['parts'].values())/context['initial_cash_cents'])}|"
    yield '\n## 目标持有期检验\n'
    yield PATH_LIMIT+'\n'
    yield '|交易日数|已到期|有行情|有同行|目标收益|相对同行|共同样本数|共同样本相对同行|'
    yield '|---:|---:|---:|---:|---:|---:|---:|---:|'
    for r in diag['horizons']:
        yield (f"|{r['days']}|{r['mature']}|{r['valid']}|{r['matched']}|{pct(r['raw'])}|{points(r['excess'])}|"
               f"{r['common']}|{points(r['common_excess'])}|")
    yield '\n## 逐日持仓与风格\n'
    yield '|日期|持仓最大行业|占比|市值覆盖|同行匹配|下跌占比|市场（元）|行业（元）|选股（元）|成本（元）|其余（元）|'
    yield '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
    for r in diag['style']:
        cols = [r['date'],r['lead'] or '—']
        cols += ['—' if r[k] is None else f'{r[k]:.2%}' for k in ('lead_weight','size_coverage','coverage','breadth')]
        cols += [f"{r['parts'][k]/100:+,.2f}" for k in PARTS]
        yield '|'+'|'.join(cols)+'|'
    yield '\n## 全部选股目标\n'
    yield '收益从次日开盘起算，目标期损益包含原持仓，截止到下一轮调仓前一日或报告期末。\n'
    yield '|信号日|排名|代码|行业|首次买入|买入股数|执行限制|截至|目标期损益（元）|'
    yield '|---|---:|---|---|---|---:|---|---|---:|'
    for r in diag['targets']:
        buy = r['first_buy'] or ('已持有' if r['already_held'] else '未买入')
        yield (f"|{r['signal']}|{r['rank']}|{r['instrument']}|{r['sector'] or '未覆盖'}|{buy}|{r['buy_qty']}|"
               f"{'、'.join(r['constraints']) or '—'}|{r['end']}|{r['pnl_cents']/100:+,.2f}|")
    yield '\n## 公告时间核对\n'
    yield EVENT_LIMIT+'\n'
    yield '|股票|公告日期|首次收录（上海）|时间关系|对应信号|次日损益日期|公告|'
    yield '|---|---|---|---|---|---|---|'
    for e in diag['events']:
        title = e['title'].replace('|','｜').replace('[','［').replace(']','］').replace('\n',' ')
        yield (f"|{e['instrument']}|{e['published']}|{e['seen'][:16]}|{e['tag']}|{e['next_signal'] or '—'}|"
               f"{e['day'] or '—'}|[{title}]({e['url']})|")


