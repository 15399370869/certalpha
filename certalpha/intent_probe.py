"""Counterfactual ordering check on synthetic prices, never a return/backtest test."""
import ast
import math
import re
from types import SimpleNamespace

from .direction_check import _declared_family
from .formula_validation import validate_formula
from .factor_reference import evaluate_reference, definition, check_definition

_PRICE = {"close","open","high","low"}
_WINDOW = {"delay","ts_delta","ts_mean","ts_std","ts_sum","ts_min","ts_max","ts_rank","ts_quantile","ts_count","idx_max","idx_min","ema","wma","resi","rsquare","corr"}
_NUMBER = r"(\d{1,4}|[一二三四五六七八九十百两]+)"
_WORD = r"(?:日|天|个交易日|交易日)"
_PATTERNS = (_NUMBER + r"\s*" + _WORD + r"\s*(?:价格|收盘价)?(?:累计收益率|区间收益率|反转|反弹|均线|均价|回看|回溯|窗口|动量|低波动|收益波动|跌幅|涨幅|跌得|涨得)",
             r"(?:回看|回溯|回看窗口|lookback|窗口)\s*(?:为|设为|=|：|:)?\s*" + _NUMBER,
             r"(?:过去|最近|近)\s*" + _NUMBER+r"\s*" + _WORD)
def _number(s):
    if s.isascii(): return int(s)
    total=unit=0
    for ch in s:
        if ch in "十百":
            total+=(unit or 1)*({"十":10,"百":100}[ch]); unit=0
        else: unit="零一二三四五六七八九".index(ch.replace("两","二"))
    return total+unit


def _price_family(text):
    lowvol = re.search(r"低波动|低波幅|波动率越低|low[ _-]?vol(?:atility)?\b", text, re.I)
    family = _declared_family(text)
    falls = re.search(r"跌幅(?:最|越|较)?大|跌(?:得|的)?(?:最多|越多|越深)|收益率(?:最|越)低|跌得最深", text)
    rises = re.search(r"涨幅(?:最|越|较)?大|涨(?:得|的)?(?:最多|越多)|收益率(?:最|越)高", text)
    if (falls or rises) and re.search(r"选|在前|靠前|优先|排前|高分|得分|分数|排名", text):
        if falls and rises or re.search("排在后|低分|得分越低|分数越低|不要选|不选", text):
            return "ambiguous"
        implied = "reversal" if falls else "momentum"
        family = "ambiguous" if family and family != implied else implied
    if lowvol:
        return "ambiguous" if family else "lowvol"
    # Earnings and volume momentum are different tasks with different inputs.
    if family == "momentum" and re.search(r"盈利动量|成交量动量|earnings momentum|volume momentum", text, re.I):
        return "other"
    relative = re.search(r"相对成交([量额])|relative[ _-]?(volume|amount)\b|(?:放量|缩量).{0,8}(?:优先|在前|靠前|高分)", text, re.I)
    if relative and not family:
        return "relative_amount" if relative[1]=="额" or (relative[2] or "").lower()=="amount" else "relative_volume"
    return family


def inspect_factor(factor, *, window_edit_verified=False):
    params=factor.get('params') or {}
    if not isinstance(params,dict): params={}
    supplied=str(factor.get('research_intent') or params.get('research_intent') or factor.get('generation_query') or '')
    desc=' '.join(str(factor.get(k) or '') for k in ('name','hypothesis','mechanism','family'))
    target=str(factor.get('target_family') or params.get('target_family') or '')
    dc=params.get('direction_contract') or {}
    if not isinstance(dc,dict): dc={}
    intent=_price_family(supplied) or _price_family(target) or _price_family(desc) or _price_family(str(dc.get('hypothesis_key','')))
    metric=definition(supplied or desc)
    if metric and not intent:
        intent="lowvol" if metric=="return_std" else "momentum"
    out=dict(syntax='unchecked',direction='not_applicable',window='not_applicable',allowed=False,
             intent=intent, expected_windows=[], price_windows=[], probes=[], reason='')
    try:
        expr=str(factor.get('expression') or '').strip()
        if not expr or len(expr)>8000: raise ValueError("公式为空或过长")
        # Use the same raw DSL as the pre-screen worker, including its AST whitelist.
        from .orchestrator import _validate_expression_ast
        _validate_expression_ast(expr)
        vf=validate_formula(expr)
        out['syntax']='pass'
    except (ValueError,SyntaxError,TypeError,RecursionError) as exc:
        out.update(syntax='fail',reason=str(exc))
        return out
    from .factor_window import selection_sign
    try:
        multiplier = selection_sign(params)
        if factor.get("direction") is not None:
            top_level = selection_sign(factor)
            if "direction" in params and multiplier != top_level:
                raise ValueError("因子方向与参数方向不一致")
            multiplier = top_level
    except ValueError as exc:
        out.update(direction="fail", reason=str(exc))
        return out
    relative = intent in ("relative_volume", "relative_amount")
    explicit = factor.get("expected_window")
    if explicit is None:
        explicit = params.get("expected_window")
    if not relative and not intent and explicit is not None:
        # An explicit target is binding even outside the established price tasks.
        from .branch_memory import window_argument
        observed=sorted({arg.value for node in ast.walk(ast.parse(expr,mode="eval"))
                         if (arg:=window_argument(node)) is not None})
        out.update(activity_windows=observed)
        if type(explicit) is not int or not 1<=explicit<=1024:
            out.update(window="fail",reason="指定回看窗口须为 1–1024 日。")
            return out
        out["expected_windows"]=[explicit]
        if not window_edit_verified and observed != [explicit]:
            out.update(window="fail",reason=f"要求回看 {explicit} 日，公式窗口为 {observed}。")
            return out
        out["window"]="pass"
    if not relative and intent not in ('reversal','momentum','lowvol','ambiguous'):
        out.update(allowed=True,reason='此机制尚无方向对照，需独立核实排序含义。')
        return out
    if intent=='ambiguous':
        out.update(direction='unverified',reason='研究意图同时包含多个机制，请明确本次要验证的因子。')
        return out
    out.update(direction='unverified',window='unverified')
    try:
        tree=ast.parse(expr,mode='eval')
        calls=[c for c in ast.walk(tree) if isinstance(c,ast.Call) and c.func.id in _WINDOW]
        if relative:
            from .factor_reference import relative_activity
            return relative_activity(out, calls, expr, vf["fields"], multiplier, supplied or desc,
                                     factor, params, window_edit_verified)
        windows=[]
        for call in calls:
            n=call.args[2 if call.func.id=='corr' else 1]
            if not isinstance(n,ast.Constant) or type(n.value)!=int or not 1<=n.value<=1024:
                raise ValueError("参考测试仅支持 1–1024 日的固定整数窗口，当前窗口未验证")
            if any(isinstance(t,ast.Name) and t.id in _PRICE for t in ast.walk(call.args[0])) or (
                call.func.id=='corr' and any(isinstance(t,ast.Name) and t.id in _PRICE for t in ast.walk(call.args[1]))):
                windows.append(n.value)
        ws=sorted(set(windows));out['price_windows']=ws
        def extract(text):
            return {_number(n) for pattern in _PATTERNS for n in re.findall(pattern,text,re.I)}
        expected=extract(supplied)
        explicit=factor.get('expected_window')
        if explicit is None: explicit=params.get('expected_window',dc.get('window',params.get('window')))

        if explicit is not None:
            if type(explicit)!=int or explicit<=0: raise ValueError("声明的回看窗口必须为正整数")
            expected.add(explicit)
        if not expected: expected=extract(desc)
        if window_edit_verified:
            # The revision validator already checked the specific AST location and target.
            expected = set()
        out['expected_windows']=sorted(expected)
        # A one-day return inside a rolling statistic is an input, not the task lookback.
        lookbacks = set(ws)
        inner_lags = {
            id(node) for outer in calls if outer.func.id not in ("delay", "ts_delta")
            for node in ast.walk(outer.args[0]) if isinstance(node, ast.Call)
        }
        one_day_calls = [c for c in calls if c.args[2 if c.func.id == "corr" else 1].value == 1]
        if (len(lookbacks) > 1 and any(id(c) in inner_lags for c in one_day_calls)
                and all(c.func.id in ("delay", "ts_delta") for c in one_day_calls)):
            lookbacks.discard(1)
        if not ws or (expected and lookbacks!=expected):
            out['window']='fail'
            raise ValueError(f"价格回看窗口不符：要求 {sorted(expected) or '有明确回看窗口'}，公式引用 {ws}")
        out['window']='pass' if expected else 'observed'
        from .orchestrator import compile_expression
        import numpy as np
        import pandas as pd
        if multiplier == -1 and (re.search(r'高分优先|高分在前|高分买入',supplied) or dc.get('position_direction')==1):
            raise ValueError("交易方向与声明的高分优先约定冲突")

        window = max(ws)
        # Price levels need N prices. A return lag or N daily returns needs N+1.
        uses_window_lag = any(c.func.id in ('delay','ts_delta') and c.args[1].value == window for c in calls)
        warmup = window if intent == 'lowvol' or uses_window_lag else window-1
        reference = evaluate_reference(expr, intent, window, vf['fields'], multiplier, warmup=warmup)
        if reference["passed"] and metric:
            reference=check_definition(reference,expr,metric,vf["fields"],multiplier)
        out['reference'] = reference
        if intent != 'reversal':
            out.update(allowed=reference['passed'], direction='pass' if reference['passed'] else 'fail',
                       reason=reference['reason'])
            return out
        n=max(64, 2*max([c.args[2 if c.func.id=='corr' else 1].value for c in calls])+8)
        k=min(max(ws),n-1)
        trajectory=np.r_[np.zeros(n-k),np.arange(1,k+1)/k]
        dates=pd.RangeIndex(n)
        # Two controlled paths. Matching end prices removes price level as an explanation.
        for equal_end in (False,True):
            x=trajectory-(1 if equal_end else 0)
            prices=pd.DataFrame({'UP':100+8*x,'DOWN':100-8*x},index=dates)
            panel=pd.concat({f:prices*(1.01 if f=='high' else .99 if f=='low' else 1) if f in _PRICE
                             else pd.DataFrame(1000.,index=dates,columns=prices.columns)
                             for f in vf['fields']},axis=1)
            values=compile_expression(SimpleNamespace(expression=expr),panel)(panel).iloc[-1]
            up,down=float(values['UP'])*multiplier,float(values['DOWN'])*multiplier
            if not all(map(math.isfinite,(up,down))): raise ValueError("两只对照股票未得到有限分数")
            out['probes'].append(dict(scenario='同终价' if equal_end else '同起价',up=up,down=down))
        ok=all(p['down']>p['up'] for p in out['probes']) and reference['passed']
        out.update(allowed=ok,direction='pass' if ok else 'fail',
                   reason='合成价格对照中下跌股的有效选股分数均更高。' if ok else reference['reason'] + ' 反转方向不符：高分优先时，下跌股必须严格排在上涨股之前。')
    except (ValueError,TypeError,SyntaxError,KeyError,IndexError,AttributeError,ArithmeticError,RecursionError) as exc:
        out['reason']=str(exc)
    return out


def chat_source(text, declared=None):
    """An explicit user selection takes priority over a generated contract."""
    from .factor_contract import DATA_SOURCES
    sources = set(re.findall(r'\b(?:static|demo|csmar)\b', text.lower(), re.ASCII))
    if len(sources) == 1:
        return sources.pop()
    return declared if declared in DATA_SOURCES else None


def _check_order(expr, fields, field, multiplier):
    """For explicit small-cap/high-BM preferences, hold everything else fixed."""
    import pandas as pd
    from .orchestrator import compile_expression
    for values in ([1., 2., 4.], [4., 2., 1.]):
        x = pd.DataFrame([values], columns=list('ABC'))
        inputs = {name: x*0+10 for name in fields | {'close'}}
        inputs[field] = x
        panel = pd.concat(inputs, axis=1)
        scores = compile_expression(SimpleNamespace(expression=expr), panel)(panel).iloc[0] * multiplier
        if (not all(map(math.isfinite, scores)) or
                not scores.rank().equals((-x.iloc[0]).rank())):
            raise ValueError(f'合成截面未满足 {field} 越小有效得分越高，检查方向及无效输入。')


def check_signal_inputs(factor):
    """Check explicit signal claims independently of self-reported observable_fields.

    These checks apply to chat candidates only. A universe condition is not an
    input to the score. Neither field presence nor ordering proves a mechanism.
    """
    from .factor_contract import DATA_SOURCES, generatable_fields
    supplied = str(factor.get('research_intent') or '')
    claim = '\n'.join([supplied] + [str(factor.get(k) or '') for k in
                      ('mechanism', 'falsifiable_hypothesis', 'hypothesis', 'signal_claim')])
    checked = validate_formula(factor['expression'])
    expr = checked['expression']
    fields = set(checked['fields'])
    source = chat_source(supplied, factor.get('data_source'))
    if source:
        missing = fields - generatable_fields(source)
        if missing:
            raise ValueError(f'{source} 未挂载 {", ".join(sorted(missing))}，说明缺口，不能换成价量代理。')
    elif not any(fields <= generatable_fields(s) for s in DATA_SOURCES):
        raise ValueError('没有单一数据源同时支持这些字段，请说明缺口，不可混用。')
    # Separate universe restrictions from the signal, e.g. "剔除小市值后按账面市值比排序".
    claim = re.sub(r'(?:剔除|排除|去掉|过滤掉)[^，。；\n]{0,28}?(?:之后|后|，)', '筛选股票池后', claim)
    claim = re.sub(r'(?:未经|未做|不做|不含|不使用|不采用)(?:市值调整|市值中性化|账面市值比|市净率)', '', claim)
    bm = re.search(r'账面市值比|账市比|账面价值与市值之比|book[- ]to[- ]market|B/M|市净率', claim, re.I)
    size = re.search(r'(?:小|大)市值(?:因子|优先|效应|溢价)|规模因子|按总市值排序', claim)
    if not bm and re.search(r'规模效应|市值因子', claim):
        size = True
    adjusted = re.search(r'(?:经|按|用)?(?:总?市值|规模)(?:调整后|调整的|中性化后的)', claim)
    shell = '壳价值' in claim
    if not (bm or size or adjusted or shell):
        return
    validate_formula(expr, required_fields=sorted(fields))
    cap = bool(fields & {'total_mv', 'float_mv'})
    book = ('pb' in fields or ('total_mv' in fields and bool(fields & {'equity', 'equity_parent'}))
            or {'bps', 'close'} <= fields and source != 'csmar')
    if bm and not book:
        raise ValueError('账面市值比需要 pb 或同口径账面权益与市值，不能用纯价量替代。'
                         '正且有效的 pb 可取倒数排序。市值剔除条件放在 validation_scope。')
    if (size or adjusted) and not cap:
        raise ValueError('规模信号或声称已做市值调整的公式缺少 total_mv 等市值输入。'
                         '若只按市值筛选股票池，应另列筛选条件，不得称已调整信号。')
    if shell and not (cap or book) and (
            re.search(r'(?:代理|衡量|度量|刻画)壳价值', claim) or
            '筛选股票池后' not in claim):
        raise ValueError('壳价值不能直接用价格波动代理。核对原文的价值变量 pb 和市值筛选字段 '
                         'total_mv，区分筛选与排序。缺数据时说明限制。')
    for field in sorted(fields & {'pb', 'total_mv'}):
        lower = (field == 'pb' and re.search(r'高(?:账面市值比|账市比)优先|低市净率优先', claim)
                 or field == 'total_mv' and '小市值优先' in claim)
        if lower and not re.search(r'\b(?:ts_\w+|delay|ema|wma|corr|slp|resi|rsquare|idx_\w+)\s*\(', expr):
            from .factor_window import selection_sign
            params = factor.get('params')
            if 'direction' in factor or not isinstance(params, dict):
                params = factor
            _check_order(expr, fields, field, selection_sign(params))


def require_factor(factor):
    result=inspect_factor(factor)
    if not result['allowed']:
        raise ValueError(result['reason'])
    check_signal_inputs(factor)
    return result
