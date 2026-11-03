"""Shared production anomaly rules. No caller PASS flag or one-off waiver is trusted.

This module deliberately has only standard-library dependencies so frozen market
bundles can replay precisely the same rules offline. A pass covers supplied
observations only; it is never permission to publish predictions or place orders.
"""
from collections import Counter
from datetime import date
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re

POLICY_VERSION = 'production-data-anomalies/1.1.0'
ACTION = 'QUARANTINE_AND_STOP_AFFECTED_TASK'
REASONS = {
    'SECURITY_ID_UNRESOLVED': '证券代码不在已支持的股票标识范围；旧 IPO/申购代码不得猜测映射',
    'LIMIT_STATE_UNKNOWN': '缺少明确涨跌停状态或有效上下限；未知不等于无涨跌幅限制',
    'LIMIT_STATE_CONFLICT': '涨跌停证据互相冲突，不能任选一个来源',
    'CORPORATE_ACTION_INCOMPLETE': '权益字段缺失或非法；缺失不得补零',
    'CORPORATE_ACTION_CONFLICT': '同一证券同日多条权益记录需要事件级核对，不能直接合并',
    'SOURCE_UNBOUND': '缺少来源或有效源文件指纹',
    'DATE_OUTSIDE_SCOPE': '日期缺失、非法或超出本次适用区间',
    'DUPLICATE_OBSERVATION': '重复状态记录，无法确定唯一输入',
    'COVERAGE_UNKNOWN': '输入或所需事件覆盖未被证明完整',
    'UNKNOWN_RULE_KIND': '未登记的异常类型不能默认放行',
}

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),default=str).encode()).hexdigest()

def policy_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def number(value):
    if isinstance(value,bool):return None
    try:
        result=Decimal(str(value))
        return result if result.is_finite() else None
    except (ValueError,InvalidOperation):return None

def day(value):
    try:return date.fromisoformat(str(value)).isoformat()
    except (ValueError,TypeError):return None

def supported_security(value, observed_date=None):
    # Supported identifier formats, NOT evidence that a security was listed.
    text=str(value);match=re.fullmatch(r'(\d{6})(?:\.(SH|SZ|BJ))?',text)
    if not match:return False
    code,suffix=match.groups()
    # 300114 became 302132 on 2025-02-17; never apply this mapping backwards.
    # SZSE issuer announcement 2025-028, published 2025-02-15:
    # https://disc.static.szse.cn/download/disc/disk03/finalpage/2025-02-15/cedb693a-f5ee-4463-9682-ea33d406b569.PDF
    if code=='302132':
        effective_day=day(observed_date)
        return effective_day is not None and effective_day>='2025-02-17' and suffix in (None,'SZ')
    market=('SH' if code.startswith(('600','601','603','605','688','689')) else
            'SZ' if code.startswith(('000','001','002','003','300','301')) else
            'BJ' if code.startswith(('4','8','92')) else None)
    return market is not None and suffix in (None,market)


def limit_conflict_fields(row):
    """Cross-check supplied raw prices only. Half-cent tolerance is frozen.

    Missing bounds remain a coverage question; never infer a limit percentage.
    Opening-only observations must not be compared with a closing status.
    """
    tol = Decimal('0.0051')
    bad = set()
    status = number(row.get('limit_status'))
    upper, lower = number(row.get('upper_limit_price')), number(row.get('lower_limit_price'))
    for name, value in [('upper_limit_price', upper), ('lower_limit_price', lower)]:
        if row.get(name) is not None and (value is None or value <= 0):
            bad.add(name)
    if upper is not None and lower is not None and upper <= lower:
        bad.update(['upper_limit_price', 'lower_limit_price'])
    prices = {k: number(row.get('raw_' + k, row.get(k))) for k in ('open', 'high', 'low', 'close')}
    for name, value in prices.items():
        supplied = row.get('raw_' + name, row.get(name)) is not None
        if supplied and (value is None or value <= 0):
            bad.add(name)
        if value is not None and ((upper is not None and value > upper + tol)
                                  or (lower is not None and value < lower - tol)):
            bad.add(name)
    up, down = row.get('is_limit_up'), row.get('is_limit_down')
    if up is True and down is True:
        bad.update(['is_limit_up', 'is_limit_down'])
    if status in (-1, 0, 1):
        for key, value, expected in [('is_limit_up', up, status == 1), ('is_limit_down', down, status == -1)]:
            if type(value) is bool and value != expected:
                bad.update(['limit_status', key])
    close = prices['close']
    # Status denotes the closing limit state, not any intraday touch.
    if close is not None and upper is not None and lower is not None and upper > lower:
        at_up, at_down = abs(close-upper) <= tol, abs(close-lower) <= tol
        if status in (-1, 0, 1) and (at_up != (status == 1) or at_down != (status == -1)):
            bad.update(['close', 'limit_status'])
        for key, value, expected in [('is_limit_up', up, at_up), ('is_limit_down', down, at_down)]:
            if type(value) is bool and value != expected:
                bad.update(['close', key])
    for key, direction in [('is_one_price_limit_up', 1), ('is_one_price_limit_down', -1)]:
        if row.get(key) is True:
            observed = [v for v in prices.values() if v is not None]
            if (status in (-1, 0, 1) and status != direction) or (len(observed) > 1 and max(observed)-min(observed) > tol):
                bad.add(key)
            target = upper if direction == 1 else lower
            if target is not None and any(abs(v-target) > tol for v in observed):
                bad.add(key)
    return sorted(bad)

def audit_rows(rows, *, kind, source, source_sha256, start, end):
    start,end=day(start),day(end)
    if start is None or end is None or start>end:raise ValueError('invalid anomaly audit scope')
    anomalies=[];seen=set();count=0
    def add(reason,row,fields=()):
        observed=day(row.get('date'));inside=observed is not None and start<=observed<=end
        item=dict(reason_code=reason,reason=REASONS[reason],instrument=str(row.get('instrument','UNKNOWN')),
            source_ref=str(source),source_sha256=str(source_sha256),
            observed_date=str(row.get('date','UNKNOWN')),
            effective_start=observed if inside else start,effective_end=observed if inside else end,
            action=ACTION,fields=list(fields),rule_version=POLICY_VERSION,
            row_source_ref=str(row.get('source_ref','')),resolution='UNRESOLVED')
        item['anomaly_id']=digest(item);anomalies.append(item)
    bound=bool(source) and isinstance(source_sha256,str) and re.fullmatch('[a-f0-9]{64}',source_sha256) is not None
    for row in rows:
        count+=1
        if not isinstance(row,dict):row={}
        if not bound:add('SOURCE_UNBOUND',row)
        observed=day(row.get('date'))
        if observed is None or not start<=observed<=end:add('DATE_OUTSIDE_SCOPE',row)
        if kind!='coverage' and not supported_security(row.get('instrument'),observed):add('SECURITY_ID_UNRESOLVED',row,['instrument'])
        key=(str(row.get('instrument')),observed)
        if key in seen:add('CORPORATE_ACTION_CONFLICT' if kind=='corporate_action' else 'DUPLICATE_OBSERVATION',row)
        seen.add(key)
        if kind=='market_state':
            status=number(row.get('limit_status'))
            explicit=status in (Decimal(-1),Decimal(0),Decimal(1))
            flags=row.get('limit_status_known') is True and all(type(row.get(f)) is bool for f in ('is_limit_up','is_limit_down'))
            flags=flags and not (row.get('is_limit_up') and row.get('is_limit_down'))
            upper,lower=number(row.get('upper_limit_price')),number(row.get('lower_limit_price'))
            bounds=upper is not None and lower is not None and upper>=lower>0
            # Explicit invalid status must not be rescued by unrelated price fields.
            invalid_status=row.get('limit_status') is not None and not explicit
            if invalid_status or not (explicit or flags or bounds):add('LIMIT_STATE_UNKNOWN',row,['limit_status','upper_limit_price','lower_limit_price'])
            conflicts = limit_conflict_fields(row)
            if conflicts:
                add('LIMIT_STATE_CONFLICT',row,conflicts)
        elif kind=='corporate_action':
            missing=[]
            for field in ('cash','split_numerator','split_denominator'):
                value=number(row.get(field))
                if value is None or value<0 or (field!='cash' and (value<=0 or value!=value.to_integral_value())):missing.append(field)
            if missing:add('CORPORATE_ACTION_INCOMPLETE',row,missing)
        elif kind=='coverage':
            if row.get('coverage_complete') is not True:add('COVERAGE_UNKNOWN',row,['coverage_complete'])
        elif kind!='identity':add('UNKNOWN_RULE_KIND',row)
    if count==0:add('COVERAGE_UNKNOWN',{'date':start,'instrument':'SCOPE'})
    return dict(schema='production-anomaly-report/v1',policy_version=POLICY_VERSION,policy_sha256=policy_hash(),
        status='BLOCKED' if anomalies else 'OBSERVED_RULES_PASS',kind=kind,
        start=start,end=end,observations=count,anomalies=anomalies,
        reason_counts=dict(Counter(a['reason_code'] for a in anomalies)),production_use_allowed=False)

def combine_reports(reports):
    reports=list(reports)
    if not reports:raise ValueError('empty anomaly checks')
    anomalies=[a for r in reports for a in r['anomalies']]
    return dict(schema='production-anomaly-report/v1',policy_version=POLICY_VERSION,policy_sha256=policy_hash(),
        status='BLOCKED' if anomalies else 'OBSERVED_RULES_PASS',
        observations=sum(r['observations'] for r in reports),anomalies=anomalies,
        reason_counts=dict(Counter(a['reason_code'] for a in anomalies)),production_use_allowed=False)

class ProductionDataBlocked(ValueError):
    def __init__(self,report):
        self.report=report
        super().__init__('production data anomalies blocked: '+', '.join(report['reason_counts']))

def require_report(report):
    if report['anomalies']:raise ProductionDataBlocked(report)
    return report

def market_scope_report(rows, grid, *, source, source_sha256):
    """Expand missing requested stock-days explicitly; never drop the denominator."""
    grid=sorted(set((str(d),str(c)) for d,c in grid))
    if not grid:raise ValueError('empty production scope')
    requested=set(grid);normalized=[];seen=set()
    for row in rows:
        instrument=str(row.get('instrument',row.get('security_id',row.get('code','UNKNOWN'))))
        key=(str(row.get('date')),instrument)
        if key not in requested:continue
        normalized.append({**row,'instrument':instrument});seen.add(key)
    normalized.extend(dict(date=d,instrument=c) for d,c in grid if (d,c) not in seen)
    return audit_rows(normalized,kind='market_state',source=source,source_sha256=source_sha256,start=grid[0][0],end=grid[-1][0])

def action_rows(rows):
    """Normalize units only when explicit; absent multiplier/cash remains absent."""
    from fractions import Fraction
    out=[]
    for row in rows:
        normalized={**row,'instrument':row.get('instrument',row.get('security_id',row.get('code'))),
            'date':row.get('date',row.get('ex_date')),
            'cash':row.get('cash',row.get('cash_dividend_per_share',row.get('cash_dividend_per_share_adjustment')))}
        if 'split_numerator' not in row and number(row.get('share_multiplier')) is not None:
            ratio=Fraction(number(row['share_multiplier']))
            normalized.update(split_numerator=ratio.numerator,split_denominator=ratio.denominator)
        out.append(normalized)
    return out
