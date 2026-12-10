"""Separate a signal's market date from its actual pre-auction seal time."""
from datetime import datetime,time,timedelta
from zoneinfo import ZoneInfo

TZ=ZoneInfo('Asia/Shanghai')


def overnight(contract):
    return contract.get('signal_seal_policy',{}).get('kind')=='next_session_preauction'


def deadline(contract,day,*,legacy_capture=False):
    day=str(day)
    if overnight(contract):
        following=next((d for d in contract['sessions'] if d>day),None)
        if following is None:raise ValueError('next exchange session is unavailable')
        return datetime.fromisoformat(following+'T09:15:00').replace(tzinfo=TZ)
    start=datetime.fromisoformat(day+'T00:00:00').replace(tzinfo=TZ)
    return start+timedelta(days=1) if legacy_capture else start.replace(hour=23)


def seal_allowed(contract,day,stamp):
    stamp=stamp.astimezone(TZ)
    begin=datetime.fromisoformat(str(day)+'T15:30:00').replace(tzinfo=TZ)
    return str(day) in contract['sessions'] and begin<=stamp<deadline(contract,day,legacy_capture=True)


def market_day(contract,stamp):
    stamp=stamp.astimezone(TZ);today=stamp.date().isoformat()
    if overnight(contract):
        for day in reversed([d for d in contract['sessions'] if d<=today][-2:]):
            try:
                if seal_allowed(contract,day,stamp):return day
            except ValueError:
                continue
    return today


def collection_allowed(day,stamp,contract=None):
    if stamp.tzinfo is None:raise ValueError('observation needs timezone')
    if stamp.astimezone(TZ).date().isoformat()==day:return True
    return bool(contract and overnight(contract) and seal_allowed(contract,day,stamp))


def collection_contract(active_path,day,campaign=None):
    if not active_path:return None
    from .forward_daily_service import checked_active
    _,_,actual,contract=checked_active(active_path)
    if campaign is not None:
        from pathlib import Path
        if actual!=Path(campaign).resolve():raise ValueError('collection campaign mismatch')
    if day not in contract['sessions'] or day<contract['first_signal_date']:
        raise ValueError('collection date outside registered campaign')
    return contract
