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
_PRICES = {"开盘价": "open", "收盘价": "close", "最高价": "high", "最低价": "low"}
_PATTERNS = (_NUMBER + r"\s*" + _WORD
             + r"\s*(?:内|的)?\s*(?:按|用|基于)?\s*(?:价格|开盘价|收盘价|最高价|最低价)?\s*(?:的)?"
             + r"(?:累计收益率|区间收益率|反转|反弹|均线|均价|回看|回溯|窗口|动量|低波动|收益波动|(?:每日|日)?收益率?的?标准差)",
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
    if lowvol:
        return "ambiguous" if family else "lowvol"
    # Earnings and volume momentum are different tasks with different inputs.
    if family == "momentum" and re.search(r"盈利动量|成交量动量|earnings momentum|volume momentum", text, re.I):
        return "other"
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
    if intent not in ('reversal','momentum','lowvol','ambiguous'):
        out.update(allowed=True,reason='未命中价格因子参考任务。')
        return out
    if intent=='ambiguous':
        out.update(direction='unverified',reason='研究意图同时包含多个机制，请明确本次要验证的因子。')
        return out
    out.update(direction='unverified',window='unverified')
    try:
        request = supplied or desc
        requested = {field for label, field in _PRICES.items() if label in request}
        if len(requested) > 1 or (metric and re.search(r"均价|复权价|结算价|成交价|VWAP", request, re.I)):
            raise ValueError("无法充分验证所要求的价格口径，请明确单一价格字段")
        price_field = next(iter(requested), "close")
        if requested and (set(vf["fields"]) & _PRICE) != requested:
            out["direction"] = "fail"
            raise ValueError(f"价格字段不匹配，要求使用 {price_field}")
        tree=ast.parse(expr,mode='eval')
        calls=[c for c in ast.walk(tree) if isinstance(c,ast.Call) and c.func.id in _WINDOW]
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
        multiplier=params.get('direction',1)
        if multiplier == -1 and (re.search(r'高分优先|高分在前|高分买入',supplied) or dc.get('position_direction')==1):
            raise ValueError("交易方向与声明的高分优先约定冲突")

        if type(multiplier) not in (float,int) or multiplier not in (-1,1):
            raise ValueError("交易方向参数无效")
        window = max(ws)
        # Price levels need N prices. A return lag or N daily returns needs N+1.
        uses_window_lag = any(c.func.id in ('delay','ts_delta') and c.args[1].value == window for c in calls)
        warmup = window if intent == 'lowvol' or uses_window_lag else window-1
        reference = evaluate_reference(expr, intent, window, vf['fields'], multiplier, warmup=warmup)
        if reference["passed"] and metric:
            reference=check_definition(reference,expr,metric,vf["fields"],multiplier,price_field=price_field)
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
                             for f in set(vf['fields']) | {'close'}},axis=1)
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


def require_factor(factor):
    result=inspect_factor(factor)
    if not result['allowed']:
        raise ValueError(result['reason'])
    return result
