"""Bounded six-candidate development activity. No independent-evidence promotion."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from .spec import FactorSpec
from .orchestrator import compile_expression
from .multifactor_pilot import chronological_splits,inner_alpha,ridge_fit,prediction

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def features_for_roster(panel,roster):
    # Preserve pre-membership history for time-series inputs. Rank at date t only
    # sees current members; raw fields are masked at each date before DSL ranks.
    calc=panel.copy();member=panel['universe_member'].eq(True)
    # Do not remove pre-membership price history from rolling windows. The DSL
    # rank wrapper, rather than raw fields, applies the decision-time pool mask.
    from .orchestrator import make_operator_env
    import ast
    outputs={}
    for row in roster:
        expr=row['expression'];tree=ast.parse(expr,mode='eval')
        env=make_operator_env(calc)
        env['rank']=lambda x:x.where(member).rank(axis=1,pct=True)
        # The same production AST validator and field gate are mandatory.
        compile_expression(FactorSpec(factor_id=row['candidate_id'],expression=expr,
            hypothesis=row['hypothesis'],economic_rationale='Unverified development hypothesis'),calc)
        out=eval(compile(tree,'<frozen-factor>','eval'),{'__builtins__':{}},env)
        outputs[row['candidate_id']]=out.where(member)*row['direction']
    joint=member.copy()
    for f in outputs.values():joint &= np.isfinite(f)
    return {k:f.where(joint).rank(axis=1,pct=True)*2-1 for k,f in outputs.items()},joint

def combination_signals(features,label,contract):
    ids=list(features);controls=ids[:2]
    methods=contract['methods'];signals={k:pd.DataFrame(np.nan,index=label.index,columns=label.columns) for k in methods}
    target=label.rank(axis=1,pct=True)*2-1
    folds=chronological_splits(label.index,initial=contract['outer']['initial_train_sessions'],
        folds=contract['outer']['folds'],horizon=contract['outer']['horizon'],gap=contract['outer']['additional_pre_test_gap'])
    records=[];fit_count=0
    for split in folds:
        train,test=split['train'],split['test'];record={'fold':split['fold'],
            'train_end':str(label.index[train[-1]].date()),'test_start':str(label.index[test[0]].date()),
            'test_end':str(label.index[test[-1]].date()),'ridge':{}}
        groups={'old_equal_control':controls,'all_six_equal':ids}
        for ident in ids[2:]:groups['old_plus_'+ident]=controls+[ident]
        for method,subset in groups.items():signals[method].iloc[test]=sum(features[k].iloc[test] for k in subset)/len(subset)
        for method,subset in [('old_ridge_control',controls),('all_six_ridge',ids)]:
            fs={k:features[k] for k in subset}
            alpha,trials=inner_alpha(fs,target,train,alphas=tuple(contract['inner']['alphas']))
            fit_count+=len(trials)*contract['inner']['folds']
            coef=ridge_fit(fs,target,train,alpha)
            signals[method].iloc[test]=prediction(fs,test,coef)
            record['ridge'][method]={'alpha':alpha,'feature_order':subset,'coefficients':coef.tolist(),'trials':trials}
        records.append(record)
    if fit_count>contract['max_total_ridge_inner_fits']:raise ValueError('Ridge inner budget exceeded')
    return signals,records,fit_count
