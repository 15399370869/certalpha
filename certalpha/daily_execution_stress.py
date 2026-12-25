"""Predeclared daily-data friction scenarios, never auction certification."""
import math


def validate_stress(config):
    allowed = {'extra_ticks', 'capacity_fraction', 'max_buy_gap', 'order_type'}
    if set(config) - allowed:
        raise ValueError('unknown daily stress setting')
    out = {'extra_ticks': 0, 'capacity_fraction': 1.0, 'max_buy_gap': None,
           'order_type': 'LIMIT', **config}
    if out['order_type'] != 'LIMIT':
        raise ValueError('auction scenario supports LIMIT only; market/FOK/IOC orders rejected')
    if type(out['extra_ticks']) is not int or not 0 <= out['extra_ticks'] <= 100:
        raise ValueError('extra_ticks must be an integer in [0,100]')
    c, g = out['capacity_fraction'], out['max_buy_gap']
    if not math.isfinite(c) or not 0 < c <= 1:
        raise ValueError('invalid historical-capacity fraction')
    if g is not None and (not math.isfinite(g) or not 0 <= g <= 1):
        raise ValueError('invalid buy gap limit')
    return out


def match_constraints(open_cents, upper, lower, reference, config):
    """Limits are raw CNY source values. Unknown limits block both directions.

    This deliberately does not guess unlimited/new-listing states from NaNs.
    Gap control represents a predeclared buy limit, not cancelling after the
    09:25 result is known. Returned reasons belong to the simulated matcher.
    """
    def price(v):
        try:
            return int(round(float(v) * 100)) if math.isfinite(float(v)) and float(v) > 0 else None
        except (ValueError, TypeError):
            return None
    up, down, ref = map(price, (upper, lower, reference))
    if up is None or down is None or down > up:
        return False, False, ['unknown_price_limits']
    if open_cents is None:
        return False, False, ['missing_open']
    reasons = []
    buy, sell = open_cents < up, open_cents > down
    if not buy: reasons.append('open_at_upper_limit')
    if not sell: reasons.append('open_at_lower_limit')
    gap = config['max_buy_gap']
    if gap is not None:
        if ref is None:
            buy = False
            reasons.append('missing_gap_reference')
        elif open_cents > ref * (1 + gap):
            buy = False
            reasons.append('buy_limit_below_open')
    return buy, sell, reasons
