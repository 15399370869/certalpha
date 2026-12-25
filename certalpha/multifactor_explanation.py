"""Version-bound explanation of a development Ridge teacher, without return labels."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.metrics import r2_score


def explain_fold(features, stored_teacher, fold, *, max_depth=3, min_samples_leaf=100):
    names=list(features)
    if not names or any(not f.index.equals(features[names[0]].index) or
                        not f.columns.equals(features[names[0]].columns) for f in features.values()):
        raise ValueError('Feature identities differ')
    train_end=pd.Timestamp(fold['train_end']); start=pd.Timestamp(fold['test_start'])
    if not (pd.Timestamp(fold['max_training_label_date']) < start and train_end < start):
        raise ValueError('Teacher training or label maturity overlaps test')
    coef=np.asarray(fold['ridge_coefficients'],dtype=float)
    if coef.shape!=(len(names),) or not np.isfinite(coef).all():
        raise ValueError('Invalid teacher coefficients')
    dates=features[names[0]].index
    train=(dates>=fold['train_start'])&(dates<=train_end)
    test=(dates>=start)&(dates<=fold['test_end'])
    if not train.any() or not test.any(): raise ValueError('Empty temporal partition')
    stack=np.stack([f.to_numpy(dtype=float) for f in features.values()],axis=-1)
    xtrain=stack[train]; valid=np.isfinite(xtrain).all(axis=-1)
    if valid.sum()<min_samples_leaf*2: raise ValueError('Insufficient explanation training rows')
    weights=np.broadcast_to(1/np.maximum(valid.sum(axis=1),1)[:,None],valid.shape)[valid]
    x=xtrain[valid]; y=x@coef
    model=DecisionTreeRegressor(max_depth=max_depth,min_samples_leaf=min_samples_leaf,random_state=29)
    model.fit(x,y,sample_weight=weights)
    template=features[names[0]].loc[test]
    teacher=pd.DataFrame(stack[test]@coef,index=template.index,columns=template.columns)
    recorded=stored_teacher.reindex(index=template.index,columns=template.columns)
    if not np.array_equal(np.isfinite(teacher),np.isfinite(recorded)):
        raise ValueError('Teacher finite mask differs from frozen predictions')
    err=np.abs(teacher.to_numpy()-recorded.to_numpy())
    maxerr=float(np.nanmax(err))
    if not np.isfinite(maxerr) or maxerr>1e-12:
        raise ValueError('Frozen teacher predictions do not match model coefficients')
    xtest=stack[test]; mask=np.isfinite(xtest).all(axis=-1)
    pred=np.full(mask.shape,np.nan); pred[mask]=model.predict(xtest[mask])
    proxy=pd.DataFrame(pred,index=template.index,columns=template.columns)
    correlations=teacher.rank(axis=1).corrwith(proxy.rank(axis=1),axis=1).dropna()
    top_overlaps=[]; daily_r2=[]
    for day in teacher.index:
        valid=teacher.loc[day].notna()&proxy.loc[day].notna()
        a=teacher.loc[day,valid]; b=proxy.loc[day,valid]
        if len(a)>=2 and a.var()>0: daily_r2.append(float(r2_score(a,b)))
        k=min(30,len(a))
        if k: top_overlaps.append(len(set(a.nlargest(k).index)&set(b.nlargest(k).index))/k)
    tree=model.tree_
    report={'fold':fold['fold'],'feature_order':names,'teacher_alpha':fold['ridge_alpha'],
        'teacher_coefficients':coef.tolist(),'train_start':fold['train_start'],'train_end':fold['train_end'],
        'test_start':fold['test_start'],'test_end':fold['test_end'],'train_rows':len(x),
        'test_rows':int(mask.sum()),'teacher_reconstruction_max_error':maxerr,
        'mean_daily_r2':float(np.mean(daily_r2)) if daily_r2 else None,
        'mean_daily_rank_correlation':float(correlations.mean()) if len(correlations) else None,
        'mean_top30_overlap':float(np.mean(top_overlaps)) if top_overlaps else None,
        'feature_importance':dict(zip(names,model.feature_importances_.tolist())),
        'exact_linear_explanation':dict(zip(names,coef.tolist())),
        'rules':export_text(model,feature_names=names,decimals=8),
        'tree':{'children_left':tree.children_left.tolist(),'children_right':tree.children_right.tolist(),
                'feature':tree.feature.tolist(),'threshold':tree.threshold.tolist(),'value':tree.value[:,0,0].tolist()},
        'independent_factor_evidence':False,'tradable_model_release':False,
        'claim_boundary':'Fidelity to this frozen teacher only. Coefficients and tree importance are not causal attribution or evidence of profitability.'}
    return report,proxy
