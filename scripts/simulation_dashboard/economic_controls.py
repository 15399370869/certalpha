"""Descriptive sensitivity checks. These are post-review supplements, never model rewards."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import io
from datetime import date,datetime,timedelta,timezone
from pathlib import Path
import json
import re
import sqlite3
from contextlib import closing

from economic_evidence import _valid_event,events,TZ
from economic_inputs import digest,avg
from economic_mechanisms import check
from economic_store import DB

VERSION='event-controls/v2'


def availability(bundle):
    """As-of coverage by cohort. Different chunks from one paper count only once."""
    packet=bundle['packet']
    r=[]
    for b in bundle['inputs']['batches']:
        day=b['signal']
        items=[e for e in packet['records'] if e['scope']=='signal' and e['signal']==day]
        def number(kind):
            return len({x['doc'] for x in items if x['kind']==kind})
        sizes=packet['pit'].get(day,{})
        row=dict(day=day,papers=number('paper'),reports=number('report'),announcements=number('announcement'),
                 peer=number('industry'),available=sizes.get('restricted_index_size'))
        for c in bundle['study']['cards']:
            left,right=[{x['doc'] for x in items if [c['mechanism'],d] in x['roles']}
                        for d in ('support','oppose')]
            row[c['id']]=dict(positive=len(left-right),negative=len(right-left),shared=len(left&right))
        r.append(row)
    return r


def regimes(bundle,controls=None):
    rows=[]
    history=bundle['inputs']
    additional=(controls or {}).get('market',{})
    series=dict(history,batches=[dict(b,market=additional.get(b['signal'],b['market'])) for b in history['batches']])
    for h in (1,3,5,10):
        spec=dict(tool='regime_spread',days=h,direction=-1,mechanism='regime')
        c=check(bundle['report'],series,spec,'state')
        data=c['rows']
        narrow=[x['value'] for x in data if x['value'] is not None and x['state']=='narrow']
        broad=[x['value'] for x in data if x['value'] is not None and x['state']=='broad_up']
        rows.append(dict(horizon=h,narrow=avg(narrow),narrow_n=len(narrow),broad=avg(broad),broad_n=len(broad),
                         spread=c['mean'],disjoint=len(c['disjoint']),status=c['status']))
    return rows


def _scoped(raw,day):
    origin=date.fromisoformat(day)-timedelta(days=7)
    groups=defaultdict(dict)
    for r in raw:
        if _valid_event(r,day):
            groups[r['id']][digest(r)]=r
    for choices in groups.values():
        if len(choices)!=1:
            continue
        r=next(iter(choices.values()))
        if (date.fromisoformat(r['published_day'])>=origin and
            datetime.fromisoformat(r['first_seen']).astimezone(TZ).date()>=origin):
            yield r


def clusters(bundle,sources):
    """Co-disclosures are measured with all eligible announcements before per-title limits."""
    from disclosures import classify
    report=bundle['report']
    labels=sources.get('sector')
    if labels is None:
        return []
    records=[]
    for b in bundle['inputs']['batches']:
        s=b['signal']
        if s not in labels.index:
            continue
        by_name=labels.loc[s].to_dict()
        target={r['instrument']:r for r in report['diagnosis']['targets'] if r['signal']==s}
        affected=defaultdict(list)
        for code,t in target.items():
            if t['sector']:
                if not isinstance(by_name.get(code),str) or by_name.get(code)!=t['sector']:
                    raise ValueError('事件对照的历史行业与目标行业不一致')
                affected[t['sector']].append(code)
        groups=defaultdict(dict)
        for e in _scoped(sources.get('events',[]),s):
            if e['stock'] in target:
                continue
            sector=by_name.get(e['stock'])
            if not isinstance(sector,str) or sector not in affected:
                continue
            for category in classify(e['title']):
                if not category or category in ('其他','其他公告'):
                    continue
                # One issuer has a single vote for a category. Keep an auditable first citation.
                by_code=groups[sector,category]
                prior=by_code.get(e['stock'])
                if not prior or (e['first_seen'],e['id'])<(prior['first_seen'],prior['id']):
                    by_code[e['stock']]=e
        for (sector,category),by_code in sorted(groups.items()):
            if len(by_code)<2:
                continue
            def performance(names):
                v=[target[k]['outcomes'].get('1',{}) for k in names]
                y=[r['value']-r['peer'] for r in v if r.get('peer') is not None and r.get('value') is not None]
                return avg(y),len(y)
            cases=sorted(affected[sector])
            controls=sorted(c for k,items in affected.items() if k!=sector for c in items)
            observed,n=performance(cases)
            other,m=performance(controls)
            records.append(dict(signal=s,sector=sector,category=category,targets=cases,matched=n,mean=observed,
                         rest=other,rest_n=m,issuers=[by_code[k] for k in sorted(by_code)]))
    return records


def supplement_market(project,bundle,sources):
    """The replay price matrix starts on the first *execution* day. For the preceding
    signal day use exact registered local bars, never the next preclose as a proxy."""
    import pandas as pd
    from economic_inputs import signal_market
    need={b['signal'] for b in bundle['inputs']['batches'] if b['market']['state']=='unknown'}
    quotes=sources.get('prices',{}).get('close')
    if not need or project is None or quotes is None or quotes.empty:
        return {}
    parts=[]
    fields=['Stkcd','Trddt','Clsprc','PreClosePrice']
    files=bundle['inputs']['sources'].get('size',{})
    for name,sig in files.items():
        if Path(name).name!=name or name[:4] not in {d[:4] for d in need}:
            continue
        path=Path(project)/'data_csmar/TRD_Dalyr'/name
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=sig:
            raise ValueError('信号日价格文件与原登记版本不同')
        import pyarrow.parquet as pq
        if not set(fields)<=set(pq.ParquetFile(io.BytesIO(raw)).schema.names):
            continue
        piece=pd.read_parquet(io.BytesIO(raw),columns=fields)
        piece['Trddt']=piece.Trddt.astype(str)
        parts.append(piece[piece.Trddt.isin(need)])
    if not parts:
        return {}
    rows=pd.concat(parts,ignore_index=True).drop_duplicates()
    if rows.empty:
        return {}
    if rows.duplicated(['Stkcd','Trddt']).any():
        raise ValueError('信号日价格记录冲突')
    result={}
    for k in fields[2:]:
        rows[k]=pd.to_numeric(rows[k],errors='coerce')
    rows=rows[(rows.Clsprc>0)&(rows.PreClosePrice>0)]
    for day in sorted(need):
        obs=signal_market({},day,rows,quotes.columns)
        if obs['count']:
            result[day]=dict(obs,source='同日登记日线',universe=len(quotes.columns))
    return result


def build(bundle,sources,*,project=None):
    """Require the *same* frozen disclosed statistics and citations, never a similar account."""
    report=bundle['report']
    if sources.get('sources')!=bundle['inputs']['sources']:
        raise ValueError('本次行业事件补充需要完全相同的行情与行业快照')
    dates=[b['signal'] for b in bundle['inputs']['batches']]
    rows,stats=events(report,sources,dates)
    frozen=[e for e in bundle['packet']['records'] if e['kind'] in ('industry','announcement')]
    if digest(rows)!=digest(frozen) or stats!=bundle['packet']['events']:
        raise ValueError('当前公告档案与原研究不一致，未拼接其他版本')
    data=dict(version=VERSION,study=digest(bundle),events=digest(sources.get('events',[])),
              market=supplement_market(project,bundle,sources),groups=clusters(bundle,sources))
    validate(bundle,data)
    return data


def validate(bundle,data):
    from disclosures import classify
    if (data['study']!=digest(bundle) or data['version']!=VERSION or not re.fullmatch('[0-9a-f]{64}',data['events'])):
        raise ValueError('行业事件与原始研究不匹配')
    missing={b['signal'] for b in bundle['inputs']['batches'] if b['market']['state']=='unknown'}
    for day,row in data['market'].items():
        if (day not in missing or row['source']!='同日登记日线' or not 0<row['count']<=row['universe'] or
                not 0<=row['breadth']<=1 or row['state']!=('broad_up' if row['breadth']>.5 else 'narrow')):
            raise ValueError('不能覆盖原有信号日市场状态')
    seen=set()
    for row in data['groups']:
        day=row['signal']
        key=day,row['sector'],row['category']
        targets={r['instrument']:r['sector'] for r in bundle['report']['diagnosis']['targets'] if r['signal']==day}
        members=row['issuers']
        if (key in seen or not row['targets'] or not row['sector'] or
                sorted(k for k,v in targets.items() if v==row['sector'])!=row['targets']
                or len(members)<2 or len({r['stock'] for r in members})!=len(members)
                or len(list(_scoped(members,day)))!=len(members)
                or any(r['stock'] in targets or row['category'] not in classify(r['title']) for r in members)):
            raise ValueError('行业披露的日期、公司或类别不符')
        seen.add(key)


def save(project,bundle,data):
    validate(bundle,data)
    path=Path(project)/DB
    content=json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True)
    with closing(sqlite3.connect(path,timeout=10)) as db,db:
        db.execute('CREATE TABLE IF NOT EXISTS controls(study TEXT, version TEXT, hash TEXT, body TEXT, '
                   'created TEXT, PRIMARY KEY(study,version))')
        db.execute('INSERT OR IGNORE INTO controls VALUES(?,?,?,?,?)',
                   (digest(bundle),VERSION,digest(data),content,datetime.now(timezone.utc).isoformat()))
        if db.execute('SELECT hash,body FROM controls WHERE study=? AND version=?',
                      (digest(bundle),VERSION)).fetchone()!=(digest(data),content):
            raise ValueError('同一研究的事件补充材料发生变化，未覆盖')


def read(project,bundle):
    from economic_store import _open
    if not (Path(project)/DB).exists():
        return None
    with closing(_open(project)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='controls'").fetchone():
            return None
        row=db.execute('SELECT hash,body FROM controls WHERE study=? AND version=?',(digest(bundle),VERSION)).fetchone()
    if not row:
        return None
    data=json.loads(row[1])
    if digest(data)!=row[0]:
        raise ValueError('行业事件补充指纹不符')
    validate(bundle,data)
    return data
