"""OTC observed prices are evidence with limited liquidity, never synthetic fills."""
import math


def daily_evidence(dates, body, manifest, original_code='002280', successor_code='400239'):
    dates=list(dates)
    if dates!=sorted(set(dates)):raise ValueError('OTC valuation dates must be sorted and unique')
    if body.get('rc')!=0 or body.get('data',{}).get('code')!=successor_code:
        raise ValueError('OTC security/business mismatch')
    if manifest['request'].get('fqt')!=0:raise ValueError('actual OTC trade prices must be unadjusted')
    by_date={}
    for raw in body['data']['klines']:
        values=raw.split(',');day=values[0]
        if day in by_date or not manifest['requested_start']<=day<=manifest['requested_end']:
            raise ValueError('OTC date duplicate or outside capture')
        if len(values)<7:raise ValueError('OTC daily bar schema incomplete')
        volume,amount=map(float,values[5:7])
        if not all(math.isfinite(v) for v in (volume,amount)) or volume<0 or amount<0:
            raise ValueError('invalid OTC numerical evidence')
        opening=close=high=low=None
        if volume>0 and amount>0:
            opening,close,high,low=map(float,values[1:5])
            if not all(math.isfinite(v) for v in (opening,close,high,low)) or min(opening,close,high,low)<=0 or not low<=min(opening,close)<=max(opening,close)<=high:
                raise ValueError('invalid observed OTC OHLC')
        by_date[day]=(opening,close,high,low,volume,amount)
    result=[]
    for day in dates:
        bar=by_date.get(str(day));traded=bool(bar and bar[4]>0 and bar[5]>0)
        flags=['OTC_NOT_MAINBOARD_EQUIVALENT','DAILY_AGGREGATE_ONLY','TRADE_COUNT_UNAVAILABLE','VOLUME_UNIT_UNVERIFIED','ORDER_BOOK_DEPTH_UNKNOWN']
        if traded and bar[2]==bar[3]:flags.append('ONE_PRICE_SESSION')
        if not traded:flags.append('NO_CURRENT_DAY_TRADE_EVIDENCE')
        result.append(dict(date=str(day),stock=original_code,market_code=successor_code,market='NEEQ_DELISTED_BOARD',
            evidence_state='OBSERVED_MARKET_PRICE' if traded else 'UNKNOWN',
            reason='POSITIVE_VOLUME_AND_AMOUNT_DAILY_BAR' if traded else 'NO_ROW_TRADE_STATUS_UNCONFIRMED' if bar is None else 'ZERO_VOLUME_OR_AMOUNT',
            observed_market_price=bar[1] if traded else None,price_type='UNADJUSTED_DAILY_LAST_TRADE',
            observed_volume_provider_units=bar[4] if bar else None,observed_amount_cny=bar[5] if bar else None,
            observed_high=bar[2] if traded else None,observed_low=bar[3] if traded else None,
            liquidity_quality='LIMITED_OTC_NO_CONTINUOUS_AUCTION_EQUIVALENCE' if traded else 'UNKNOWN',
            representativeness_quality='LAST_TRADE_ONLY_DEPTH_UNVERIFIED' if traded else 'UNKNOWN',
            quality_flags=';'.join(flags),source_page=manifest['source_page'],
            source_response_sha256=manifest['response_sha256'],retrieved_at=manifest['retrieved_at'],
            valuation_mapping_status='ADJUSTED_UNIT_TO_SUCCESSOR_SHARE_RATIO_UNVERIFIED',
            share_mapping_verified=False,execution_evidence=False))
    return result
