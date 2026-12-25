"""Operator-facing diagnostics from the selected experiment's verified evidence only."""
import csv
from hashlib import sha256
from io import StringIO
import json
import math


def supplemental(folder, plan):
    # The previous release exported signal-only results separately. Never trust
    # an unbound spreadsheet, or infer anything about blocked trading from it.
    path = folder/'复核文件指纹.json'
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        hashes = json.loads(path.read_bytes())
        def verified(name):
            p = folder/name
            raw = p.read_bytes()
            if p.is_symlink() or sha256(raw).hexdigest()!=hashes[name]:
                raise ValueError('指纹不符')
            return raw
        verified('seal.json')
        verified('registration.json')
        rows = list(csv.DictReader(StringIO(verified('独立信息与预测.csv').decode('utf-8-sig'))))
        if [r['公式'] for r in rows]!=[c['expression'] for c in plan['candidates']]:
            return {}
        return {c['run']:{k:interval(r, col) for k,col in (
            ('residual','条件RankIC'),('prediction','预测增量'),('double_sort','双排序收益差'))}
                for r,c in zip(rows,plan['candidates']) if r['交易审核']=='blocked'}
    except (ValueError, OSError, TypeError, KeyError, csv.Error):
        return {}


def interval(row,col):
    mean,lo,hi = [float(row[col+s]) for s in ('','下界','上界')]
    if not all(math.isfinite(v) for v in (mean,lo,hi)) or not lo<=mean<=hi:
        raise ValueError('无效区间')
    return dict(mean=mean,lower=lo,upper=hi)


def attribution(ports):
    """B-A0 if the original pool is available, otherwise B-A with an explicit label."""
    key = 'original' if 'original' in ports else 'baseline'
    a,b = ports[key],ports['augmented']
    try:
        for p in (a,b):
            if p['trade_journal']['complete'] is not True:
                return None
            j = p['trade_journal']
            realized = j['daily'][-1]['equity_cents']/j['initial_cash_cents']-1
            if not math.isclose(realized,p['summary']['net_return'],abs_tol=1e-9):
                return None
        if any(a['trade_journal'][k]!=b['trade_journal'][k] for k in ('dates','initial_cash_cents','initial_date')):
            return None
        a,b = a['summary'],b['summary']
        gross = b['gross_return']-a['gross_return']
        saved = (a['gross_return']-a['net_return'])-(b['gross_return']-b['net_return'])
        net = b['net_return']-a['net_return']
        if not all(math.isfinite(v) for v in (gross,saved,net)):
            return None
        return dict(basis='B−A0' if key=='original' else 'B−A',gross=gross,saved=saved,net=net,
                    cost_driven=net>0 and gross<=0 and saved>0)
    except (KeyError,TypeError,IndexError,ZeroDivisionError):
        return None


def guide(row):
    if row['status']=='blocked':
        return '交易结算受阻，请核对公司行动的获配或处置依据。' if '非整股' in row.get('reason','') else '核对阻断原因，不将缺失结果视为零收益。'
    audit = row.get('audit')
    if not audit:
        return '旧版配对记录，缺少完整的独立信息和原范围对照，暂不判断独立价值。'
    if audit['decision']=='review':
        return '仅达到开发期复核条件。核对压力测试、选择偏差和独立样本资格。'
    if not audit.get('risk_ok'):
        return '风险限制未满足，核对回撤和换手变化，停止本轮晋级。'
    if (row.get('attribution') or {}).get('cost_driven'):
        return '毛收益未提高，净改善来自节省成本。另行登记同换手基准，检验平滑原信号能否实现类似效果。'
    return '未通过增量检验，停止晋级。' if audit['decision']=='未通过' else '增量证据不足，保留原判定，等待新样本。'
