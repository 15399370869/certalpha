"""Same-day ST evidence reconciliation; no forward fill or subtype guessing."""
import pandas as pd


def reconcile_st(primary, suspension, dates, codes):
    from .state_rulings import load_rulings, verify_ruling
    rulings = load_rulings()
    def cells(frame, date_col, code_col, value_col):
        out = {}
        frame = frame[[date_col, code_col, value_col]].copy()
        frame[date_col] = pd.to_datetime(frame[date_col], errors='coerce')
        frame[code_col] = frame[code_col].astype(str).str.split('.').str[0].str.zfill(6)
        frame = frame[frame[date_col].isin(dates) & frame[code_col].isin(codes)]
        for _, row in frame.iterrows():
            day = pd.to_datetime(row[date_col], errors='coerce')
            code = str(row[code_col]).split('.')[0].zfill(6)
            if day not in dates or code not in codes:
                continue
            value = row[value_col]
            if pd.isna(value) or not str(value).strip():
                continue
            key = (day, code)
            value = str(value).strip().upper()
            if key in out and out[key] != value:
                raise ValueError('conflicting same-day ST source records')
            out[key] = value
        return out

    names = cells(primary, 'TradingDate', 'Symbol', 'ShortName')
    flags = cells(suspension, 'Suspdate', 'Stkcd', 'ST')
    st = pd.DataFrame(pd.NA, index=dates, columns=codes, dtype='boolean')
    star = st.copy()
    delisting = st.copy()
    risk = st.copy()
    for key in names.keys() | flags.keys():
        name, flag = names.get(key), flags.get(key)
        known_flag = flag in ('Y', 'N')
        ruling = rulings.get((key[0].strftime('%Y-%m-%d'), key[1]))
        if ruling is not None and name is not None and known_flag:
            verify_ruling(ruling, name, flag)
            for frame, field in ((st,'is_st'),(star,'is_star_st'),(delisting,'is_delisting_period'),(risk,'is_risk_warning')):
                frame.loc[key[0],key[1]] = pd.NA if ruling[field] is None else ruling[field]
            continue
        if name is not None:
            if '退' in name:
                # Delisting is a separate state, not evidence of an ordinary stock.
                delisting.loc[key[0],key[1]] = True
                risk.loc[key[0],key[1]] = True
                continue
            value = 'ST' in name
            if known_flag and value != (flag == 'Y'):
                raise ValueError('conflicting ST name and suspension evidence: ' + str(key))
            st.loc[key[0], key[1]] = value
            star.loc[key[0], key[1]] = '*ST' in name
            delisting.loc[key[0],key[1]] = False
            risk.loc[key[0],key[1]] = value
        elif known_flag:
            st.loc[key[0], key[1]] = flag == 'Y'
            risk.loc[key[0],key[1]] = flag == 'Y'
            # A general positive ST flag does not identify the *ST subtype.
            if flag == 'N':
                star.loc[key[0], key[1]] = False
    return {'is_st': st, 'is_star_st': star, 'is_delisting_period': delisting, 'is_risk_warning': risk}
