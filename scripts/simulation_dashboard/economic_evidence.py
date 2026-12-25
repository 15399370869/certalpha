"""Evidence candidates for mechanism review, local only. A search direction is not a finding."""
from __future__ import annotations

from collections import Counter,defaultdict
from datetime import date,datetime,time,timedelta
import re
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from economic_inputs import digest

TZ = ZoneInfo('Asia/Shanghai')
VERSION='economic-evidence/v1'
# Directions describe the query, never the meaning of an entire paper.
QUERIES = {
    'pressure':(('短期反转','trend reversal','market impact'),('动量效应','momentum')),
    'continuation':(('动量效应','momentum'),('短期反转','trend reversal','market impact')),
    'style':(('市值因子','size effect','行业轮动'),('行业中性','idiosyncratic momentum')),
    'liquidity':(('交易冲击','market impact','交易成本'),('流动性溢价','liquidity premium')),
    'regime':(('市场状态','market volatility'),('因子稳定性','factor momentum')),
    'opening':(('隔夜反转','opening price','交易冲击'),('日内动量','intraday momentum')),
}
SIGNS=('support','oppose')


def boundary(day):
    return datetime.combine(date.fromisoformat(day),time(15),TZ)


def known(stamp,day):
    try:
        dt=datetime.fromisoformat(stamp)
        return dt.utcoffset() is not None and dt<=boundary(day)
    except (TypeError,ValueError):
        return False


def _reference(row):
    item=dict(row)
    item['ref']='E'+digest(row)[:16]
    return item


def literature(index,mechanisms,signals,*,retrieve=None):
    if retrieve is None:
        from certalpha.rag_evidence import build_evidence_packet as retrieve
    queries=defaultdict(list)
    for mechanism in mechanisms:
        for sign,words in zip(SIGNS,QUERIES[mechanism],strict=True):
            for q in words:
                queries[q].append([mechanism,sign])
    refs={}
    stats={}
    for s in [*signals,None]:
        cutoff=boundary(s).isoformat() if s else None
        for q,roles in sorted(queries.items()):
            # PIT search MUST use the adapter before any scoring, never post-filter top-k.
            packet=retrieve(q,index,top_k=5,as_of=cutoff,per_chunk_chars=650)
            diag=packet.get('pit_diagnostic') or {}
            if s:
                stats[s]={k:int(diag.get(k,0)) for k in ('total_chunks','pit_filter_available_at_unknown',
                            'pit_filter_available_at_future','restricted_index_size')}
            for row in packet['entries']:
                doc=row['doc']
                if (not row['permissions'].get('exploratory_context') or not row['excerpt'].strip()
                        or row['retrieval_confidence'] not in ('strong','exact_title','exact_text','exact_topic')):
                    continue
                if s:
                    receipt=row.get('availability_receipt') or {}
                    if (not known(row.get('available_at'),s)
                            or row.get('available_at')!=receipt.get('available_at')
                            or receipt.get('document_sha256')!=row['document_sha256']):
                        continue
                # Unknown dates are background only. They never compete with pre-signal hits.
                key=(s or '',row['chunk_id'])
                if key not in refs:
                    kind=('paper' if doc.startswith(('papermine_','ai_mining_papers/')) else
                          'report' if doc.startswith(('ht_','gf_','reading_notes_')) else 'note')
                    refs[key]=dict(kind=kind,scope='signal' if s else 'background',signal=s,doc=doc,
                        title=row['heading'][:260],available=row.get('available_at') if s else None,
                        document_sha256=row['document_sha256'],chunk=row['chunk_id'],
                        start=row['char_start'],end=row['char_end'],grade=str(row.get('evidence_grade') or '未分级'),
                        page=row.get('page_number') if row.get('page_verified') else None,
                        query=[],roles=[],excerpt=row['excerpt'],excerpt_sha256=digest(row['excerpt']))
                item=refs[key]
                if q not in item['query']:
                    item['query'].append(q)
                for role in roles:
                    if role not in item['roles']:
                        item['roles'].append(role)
    # Do not double-count the same text as a retrospective and an available source.
    present={v['chunk'] for v in refs.values() if v['scope']=='signal'}
    results=[_reference(v) for v in refs.values() if v['scope']=='signal' or v['chunk'] not in present]
    return results,stats


def _valid_event(record,day):
    try:
        link=urlsplit(record['url'])
        observed=datetime.fromisoformat(record['first_seen'])
        return (link.scheme=='https' and link.hostname=='static.cninfo.com.cn' and not link.username
                and not link.password and bool(record['id']) and bool(str(record['title']).strip())
                and known(record['first_seen'],day) and re.fullmatch('[0-9]{6}',record['stock'])
                and date.fromisoformat(record['published_day'])<=observed.astimezone(TZ).date())
    except (TypeError,ValueError,KeyError):
        return False


def events(report,sources,signals):
    from disclosures import classify
    targets=defaultdict(dict)
    for r in report['diagnosis']['targets']:
        targets[r['signal']][r['instrument']]=r['sector']
    end=report['scope']['valuation_day']
    raw=sources.get('events',[])
    sectors=sources.get('sector')
    rows=[]
    counts={}
    seen={}
    collisions=set()
    for r in raw:
        if not _valid_event(r,end):
            continue
        uid=r['id']
        if uid in seen and seen[uid]!=r:
            collisions.add(uid)
        seen[uid]=r
    clean=[rec for uid,rec in sorted(seen.items()) if uid not in collisions]
    for s in signals:
        categories=defaultdict(list)
        sector_map=sectors.loc[s].to_dict() if sectors is not None and s in sectors.index else {}
        earliest=date.fromisoformat(s)-timedelta(days=7)
        target=targets[s]
        industries={v for v in target.values() if v}
        candidates=clean
        if collisions:
            # A conflicting version seen *later* must not suppress a previously
            # unambiguous announcement in an earlier time slice.
            prior=defaultdict(dict)
            for item in raw:
                if _valid_event(item,s):
                    prior[item['id']][digest(item)]=item
            candidates=[next(iter(v.values())) for _,v in sorted(prior.items()) if len(v)==1]
        for r in candidates:
            if (not _valid_event(r,s) or date.fromisoformat(r['published_day'])<earliest
                    or datetime.fromisoformat(r['first_seen']).astimezone(TZ).date()<earliest):
                continue
            code=r['stock']
            if code in target:
                kind,sector='announcement',target[code]
            elif sector_map:
                sector=sector_map.get(code)
                if not isinstance(sector,str) or sector not in industries:
                    continue
                kind='industry'
            else:
                continue
            tags=classify(r['title'])
            category='、'.join(tags) or '其他'
            # An event title never proves a direction of return. It can motivate a control.
            flag='risk' if re.search('风险提示|异常波动|减持|亏损|下修|立案|处罚',r['title']) else (
                'offset' if re.search('增持|回购|预增|中标|扭亏',r['title']) else 'context')
            categories[kind,flag].append(dict(kind=kind,scope='signal',signal=s,doc=r['id'],
                title=r['title'][:300],instrument=code,sector=sector,available=r['first_seen'],
                published=r['published_day'],url=r['url'],category=category,flag=flag,roles=[],
                document_sha256=digest(r)))
        counts[s]={}
        for (kind,flag),items in sorted(categories.items()):
            counts[s][kind+'_'+flag]=len(items)
            limit=4 if kind=='announcement' else 2
            for v in sorted(items,key=lambda x:(x['available'],x['doc']),reverse=True)[:limit]:
                rows.append(_reference(v))
    # Reactions after signal are kept apart and cannot enter pre-signal evidence.
    for item in report['diagnosis'].get('events',[]):
        if item.get('day') and item.get('pnl_cents') is not None and known(item.get('seen'),end):
            observed=datetime.fromisoformat(item['seen']).astimezone(TZ).date().isoformat()
            if not observed<item['day']<=end:
                continue
            rows.append(_reference(dict(kind='announcement',scope='reaction',signal=None,
                available=item['seen'],published=item['published'],day=item['day'],doc=item['id'],
                instrument=item['instrument'],title=item['title'][:300],category=item['category'],
                url=item['url'],pnl_cents=item['pnl_cents'],document_sha256=digest(item),roles=[])))
    return rows,dict(total=len(raw),usable=len(clean),conflicting=len(collisions),per_signal=counts)


def collect(report,sources,mechanisms,*,index=None):
    from certalpha._paths import NOTES_DIR
    from certalpha.rag_evidence import get_index
    signals=sorted({r['signal'] for r in report['diagnosis']['targets']})
    unavailable=None
    try:
        index=index or get_index(NOTES_DIR,literature_only=True,purpose='local_index')
        docs,pit=literature(index,mechanisms,signals)
        corpus=index.corpus_version
    except (FileNotFoundError,OSError,ValueError,KeyError,RuntimeError) as exc:
        docs,pit,corpus=[],{},None
        unavailable='文献索引或权限核验失败，本次没有使用文献。'+type(exc).__name__
    material,details=events(report,sources,signals)
    return dict(version=VERSION,report_sha256=report['report_sha256'],mechanisms=list(mechanisms),
                corpus=corpus,records=docs+material,events=details,pit=pit,unavailable=unavailable)


def verify_packet(packet,report,mechanisms):
    if (packet['report_sha256']!=report['report_sha256'] or packet['version']!=VERSION
            or packet['mechanisms']!=list(mechanisms)):
        raise ValueError('证据包与研究的账户或机制不符')
    signals={r['signal'] for r in report['diagnosis']['targets']}
    used=set()
    for entry in packet['records']:
        ref=entry['ref']
        if ref in used or ref!=_reference({k:v for k,v in entry.items() if k!='ref'})['ref']:
            raise ValueError('证据引用重复或已变更')
        used.add(ref)
        scope=entry['scope']
        if scope not in ('signal','background','reaction'):
            raise ValueError('证据范围不明')
        if scope=='signal' and (entry['signal'] not in signals or not known(entry['available'],entry['signal'])):
            raise ValueError('使用了未知或晚于信号的材料')
        if scope!='signal' and entry.get('signal') is not None:
            raise ValueError('事后材料不能进入原始信号')
        if entry['kind'] in ('paper','report','note'):
            expected={(m,s) for m in mechanisms for s,words in zip(SIGNS,QUERIES[m],strict=True)
                      if any(q in words for q in entry['query'])}
            if (scope=='reaction' or digest(entry['excerpt'])!=entry['excerpt_sha256'] or not entry['roles']
                    or not str(entry['excerpt']).strip() or not re.fullmatch('[0-9a-f]{64}',entry['document_sha256'])
                    or len(entry['roles'])!=len(expected) or set(map(tuple,entry['roles']))!=expected):
                raise ValueError('文献内容或检索方向不匹配')
        elif entry['kind'] in ('industry','announcement'):
            asof=entry['signal'] if scope=='signal' else report['scope']['valuation_day']
            if scope=='background' or not _valid_event(dict(url=entry['url'],first_seen=entry['available'],
                    published_day=entry['published'],stock=entry['instrument'],title=entry['title'],id=entry['doc']),asof):
                raise ValueError('公告来源或时点错误')
            if scope=='reaction' and not datetime.fromisoformat(entry['available']).astimezone(TZ).date().isoformat()<entry['day']<=asof:
                raise ValueError('公告不能解释更早的交易')
        else:
            raise ValueError('未知来源类别')


def summary(packet):
    """Safe for the model. Count unique source documents, not chunks or signal repetitions."""
    by_mechanism={}
    for m in packet['mechanisms']:
        groups={s:{r['doc'] for r in packet['records'] if r['scope']=='signal' and [m,s] in r['roles']} for s in SIGNS}
        by_mechanism[m]=dict(support=len(groups['support']),oppose=len(groups['oppose']),
                             shared=len(groups['support']&groups['oppose']))
    def count(scope,kind):
        return len({r['doc'] for r in packet['records'] if r['scope']==scope and r['kind']==kind})
    return dict(directions=by_mechanism,announcements=count('signal','announcement'),
                industry_events=count('signal','industry'),later_reactions=count('reaction','announcement'),
                background=sum(count('background',k) for k in ('paper','report','note')),
                document_status='RETRIEVAL_ONLY')
