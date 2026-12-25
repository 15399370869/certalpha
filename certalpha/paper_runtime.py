"""Restricted paper notation interpreter. Never eval text or extend the trading DSL."""
import ast
import math
import operator
import re
import numpy as np
import pandas as pd

WINDOW={"delay","ts_delta","ts_max","ts_min","ts_sum","ts_std","ts_rank","decay_linear",
        "ts_argmax","ts_argmin","product","corr","covariance"}
ALIASES={"correlation":"corr","delta":"ts_delta","sum":"ts_sum","stddev":"ts_std",
         "min":"ts_min","max":"ts_max"}
ARITY={**dict.fromkeys(WINDOW,2),"corr":3,"covariance":3,"choose":3,
       **dict.fromkeys(("abs","sign","log","rank","scale","by_industry"),1)}
FIELDS={"volume","amount","high","low","close","open","vwap","returns"}
BIN={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,
     ast.Pow:operator.pow,ast.Lt:operator.lt,ast.Gt:operator.gt,ast.Eq:operator.eq,
     ast.LtE:operator.le,ast.GtE:operator.ge}


def conditional(text):
    """Convert only balanced, parenthesized ternaries inside the pinned appendix."""
    stack=[""]
    for ch in text:
        if ch=="(":
            stack.append("")
        elif ch==")":
            if len(stack)==1:
                raise ValueError("括号不完整")
            part=stack.pop()
            if "?" in part:
                cond,arms=part.split("?")
                yes,no=arms.split(":")
                part=f"choose({cond},{yes},{no})"
            stack[-1]+="("+part+")"
        else:
            stack[-1]+=ch
    if len(stack)!=1:
        raise ValueError("括号不完整")
    return stack[0]


def normalize(text):
    if len(text)>1200 or not re.fullmatch(r"[a-zA-Z_0-9(),. +\-*/?:<>=|^]+",text):
        raise ValueError("语法待核")
    text=text.lower()
    if "indclass.sector" in text or "indclass.subindustry" in text:
        raise ValueError("行业层级无对应证据")
    if "signedpower" in text:
        raise ValueError("负数幂符号约定待核")
    if re.search(r"\badv\d+",text) and re.search(r"\bvolume\b",text):
        raise ValueError("成交金额与成交股数不可直接混用")
    text=re.sub(r",\s*indclass\.industry\s*\)",")",text).replace("indneutralize","by_industry")
    text=conditional(text.replace("||"," or ").replace("^","**"))
    tree=ast.parse(text,mode="eval")
    fields=set()
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float) and 0<=n.value<=500:
            return
        if isinstance(n,ast.Name):
            if re.fullmatch(r"adv[1-9]\d{0,2}",n.id):
                fields.add("amount")
            elif n.id in FIELDS:
                fields.add("close" if n.id=="returns" else n.id)
            else:
                raise ValueError("缺少可核实字段")
        elif isinstance(n,ast.BinOp) and type(n.op) in BIN:
            visit(n.left)
            visit(n.right)
            if (isinstance(n.op,ast.Pow) and not isinstance(n.left,(ast.Call,ast.Name))
                    and not (isinstance(n.left,ast.BinOp) and isinstance(n.right,ast.Constant) and n.right.value<=5)):
                raise ValueError("复合幂待核")
        elif isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):
            visit(n.operand)
        elif isinstance(n,ast.Compare) and len(n.ops)==1 and type(n.ops[0]) in BIN:
            visit(n.left)
            visit(n.comparators[0])
        elif isinstance(n,ast.BoolOp) and isinstance(n.op,ast.Or) and len(n.values)==2:
            for v in n.values:
                visit(v)
        elif isinstance(n,ast.Call) and isinstance(n.func,ast.Name):
            op=n.func.id=ALIASES.get(n.func.id,n.func.id)
            if n.keywords or op not in ARITY or len(n.args)!=ARITY[op]:
                raise ValueError("算子或参数待核")
            if op=="by_industry":
                fields.add("industry")
            if op in WINDOW:
                last=n.args[-1]
                if not isinstance(last,ast.Constant) or type(last.value) not in (int,float):
                    raise ValueError("窗口需为固定数值")
                window=math.floor(last.value)
                if not 1<=window<=250 or (op in ("corr","covariance","ts_std") and window<2):
                    raise ValueError("窗口长度不足")
                n.args[-1]=ast.Constant(window)
            for a in n.args:
                visit(a)
        else:
            raise ValueError("表达式结构待核")
    visit(tree.body)
    if not fields:
        raise ValueError("缺少行情字段")
    return ast.unparse(tree),sorted(fields)


def neutral(values,groups,eligible):
    """Cross-sectional demean within the same day and known P0203 group."""
    x=values.where(eligible & groups.notna())
    flat=pd.DataFrame({"x":x.to_numpy().ravel(),"group":groups.to_numpy().ravel(),
                       "day":np.repeat(np.arange(len(x)),len(x.columns))})
    g=flat.groupby(["day","group"],sort=False).x
    result=(flat.x-g.transform("mean")).where(g.transform("count")>=2)
    return pd.DataFrame(result.to_numpy().reshape(x.shape),index=x.index,columns=x.columns)


def calculate(expression,panel,eligible):
    """Only called for pinned normalized expressions. Missing comparisons stay missing."""
    def frame(v):
        return v if isinstance(v,pd.DataFrame) else pd.DataFrame(v,index=eligible.index,columns=eligible.columns)
    def clean(x):
        return x.where(np.isfinite(x)) if isinstance(x,pd.DataFrame) else x
    def binary(k,a,b):
        if k is ast.Div and isinstance(b,pd.DataFrame):
            b=b.where(b.ne(0))
        if k is ast.Or:
            return ((frame(a)>0)|(frame(b)>0)).astype(float).where(frame(a).notna()&frame(b).notna())
        result=BIN[k](a,b)
        if k in (ast.Lt,ast.Gt,ast.Eq,ast.LtE,ast.GtE):
            return frame(result).astype(float).where(frame(a).notna()&frame(b).notna())
        return clean(result)
    def fn(op,x,*args):
        if op=="choose":
            return frame(args[0]).where(x.eq(1),frame(args[1])).where(x.notna())
        if op=="rank":
            return x.where(eligible).rank(axis=1,pct=True)
        if op=="scale":
            x=x.where(eligible)
            return x.div(x.abs().sum(axis=1).replace(0,np.nan),axis=0)
        if op=="by_industry":
            return neutral(x,panel["industry"],eligible)
        if op=="log":
            return np.log(x.where(x>0))
        if op=="abs":
            return abs(x)
        if op=="sign":
            return np.sign(x)
        w=args[-1]
        if op=="delay":
            return x.shift(w)
        if op=="ts_delta":
            return x.diff(w)
        roll=x.rolling(w,min_periods=w)
        if op=="ts_rank":
            return roll.rank(pct=True)
        if op in ("ts_argmax","ts_argmin","product","decay_linear"):
            windows=np.lib.stride_tricks.sliding_window_view(x.to_numpy(dtype=float),w,axis=0)
            if op=="decay_linear":
                values=windows @ (np.arange(1,w+1)*2/(w*(w+1)))
            elif op=="product":
                values=np.prod(windows,axis=-1)
            else:
                values=(np.argmax if op=="ts_argmax" else np.argmin)(windows,axis=-1)+1
                values=np.where(np.isfinite(windows).all(axis=-1),values,np.nan)
            return pd.DataFrame(values,index=x.index[w-1:],columns=x.columns).reindex(x.index)
        if op=="corr":
            y=args[0]
            other=y.rolling(w)
            valid=roll.min().lt(roll.max())&other.min().lt(other.max())
            c=roll.corr(y)
            return c.where(valid&c.abs().le(1.00001)).clip(-1,1)
        if op=="covariance":
            return roll.cov(args[0])
        return {"ts_min":roll.min,"ts_max":roll.max,"ts_sum":roll.sum,"ts_std":roll.std}[op]()
    def read(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):
            return n.value
        if isinstance(n,ast.Name):
            if n.id=="returns":
                return panel["close"].pct_change(fill_method=None)
            if re.fullmatch(r"adv[1-9]\d{0,2}",n.id):
                return panel["amount"].rolling(int(n.id[3:])).mean()
            if n.id in FIELDS:
                return panel[n.id]
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):
            return -read(n.operand)
        if isinstance(n,ast.BinOp):
            return binary(type(n.op),read(n.left),read(n.right))
        if isinstance(n,ast.Compare) and len(n.ops)==1:
            return binary(type(n.ops[0]),read(n.left),read(n.comparators[0]))
        if isinstance(n,ast.BoolOp) and isinstance(n.op,ast.Or) and len(n.values)==2:
            return binary(ast.Or,*map(read,n.values))
        if (isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and not n.keywords
                and ARITY.get(n.func.id)==len(n.args)):
            return clean(fn(n.func.id,*map(read,n.args)))
        raise ValueError("未知论文运算")
    with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
        return clean(read(ast.parse(expression,mode="eval").body)).where(eligible)
