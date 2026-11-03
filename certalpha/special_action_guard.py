"""Known nonstandard events must not enter the ordinary pro-rata ledger.

These are quarantine classifications, not settlement certification. Identity is
the CD_Dividend composite key; no whole-security exclusion is applied.
"""
SPECIAL_EVENTS = {
    ('000035', '2012', '3', '1'): 'RESTRUCTURING_PROPERTY_ACCOUNT',
    ('600817', '2012', '3', '1'): 'RESTRUCTURING_TRANSFER_AND_DATE_CONFLICT',
    ('000751', '2013', '3', '1'): 'CREDITOR_ALLOCATION',
    ('000935', '2012', '3', '1'): 'COMPENSATION_ELIGIBILITY_REQUIRED',
    ('000972', '2012', '3', '1'): 'RESTRUCTURING_DEBT_SETTLEMENT',
    ('002131', '2012', '3', '1'): 'COMPENSATION_ELIGIBILITY_REQUIRED',
    ('000155', '2016', '3', '1'): 'RESTRUCTURING_INVESTOR_ALLOCATION',
    ('002608', '2016', '3', '1'): 'CREDITOR_ALLOCATION',
}


def special_action_reason(key, row):
    if tuple(key) in SPECIAL_EVENTS:
        return SPECIAL_EVENTS[tuple(key)]
    text = ''.join(str(row.get(k)) if row.get(k) is not None else '' for k in ('Annocont', 'Trfojb'))
    for phrase in ('不向股东分配', '不向原股东', '原股东持股数量不变',
                   '债权人账户', '破产企业财产处置', '原股东外的其他股东'):
        if phrase in text:
            return 'NONSTANDARD_BENEFICIARY_REVIEW_REQUIRED'
    return None
