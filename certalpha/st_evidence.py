"""Same-day ST evidence reconciliation; no forward fill or subtype guessing."""
import numpy as np
import pandas as pd


def reconcile_st(primary, suspension, dates, codes):
    from .state_rulings import load_rulings, verify_ruling
    rulings = load_rulings()
    days, symbols = pd.Index(dates), pd.Index(codes)
    day_labels = days.strftime('%Y-%m-%d')
    shape = (len(days), len(symbols))

    def cells(frame, date_col, code_col, value_col):
        # Normalize once. Repeated DataFrame.loc writes and a linear scan of
        # the stock list for every row dominate large historical backtests.
        row = days.get_indexer(pd.to_datetime(frame[date_col], errors='coerce'))
        symbol = frame[code_col].astype(str).str.split('.', n=1, regex=False).str[0].str.zfill(6)
        col = symbols.get_indexer(symbol)
        keep = (row >= 0) & (col >= 0) & frame[value_col].notna().to_numpy()
        values = frame.loc[keep, value_col].astype(str).str.strip().str.upper()
        out = np.full(shape, None, dtype=object)
        for i, j, value in zip(row[keep], col[keep], values):
            if not value:
                continue
            if out[i, j] is not None and out[i, j] != value:
                raise ValueError('conflicting same-day ST source records')
            out[i, j] = value
        return out

    names = cells(primary, 'TradingDate', 'Symbol', 'ShortName')
    flags = cells(suspension, 'Suspdate', 'Stkcd', 'ST')
    outputs = {key: np.full(shape, None, dtype=object) for key in
               ('is_st', 'is_star_st', 'is_delisting_period', 'is_risk_warning')}
    st, star, delisting, risk = outputs.values()
    for i, day in enumerate(day_labels):
        for j, (name, flag) in enumerate(zip(names[i], flags[i])):
            known_flag = flag in ('Y', 'N')
            if name is None:
                if known_flag:
                    st[i, j] = risk[i, j] = flag == 'Y'
                    # A general positive flag does not identify the *ST subtype.
                    if flag == 'N':
                        star[i, j] = False
                continue
            ruling = rulings.get((day, symbols[j])) if known_flag else None
            if ruling is not None:
                verify_ruling(ruling, name, flag)
                for field, values in outputs.items():
                    values[i, j] = ruling[field]
                continue
            if '退' in name:
                delisting[i, j] = risk[i, j] = True
                continue
            value = 'ST' in name
            if known_flag and value != (flag == 'Y'):
                raise ValueError('conflicting ST name and suspension evidence: ' + str((days[i], symbols[j])))
            st[i, j] = risk[i, j] = value
            star[i, j] = '*ST' in name
            delisting[i, j] = False
    return {key: pd.DataFrame(values, index=dates, columns=codes, dtype='boolean')
            for key, values in outputs.items()}
