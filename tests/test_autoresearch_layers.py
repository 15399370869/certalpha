from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from certalpha.autoresearch_layers import (contrast, returns, read_review, review_file,
    check_path, digest, SCHEMA)
from certalpha.factor_diagnostics import simulate, BUY, SELL


def test_separate_gates_and_same_day_contrast():
    dates = pd.Index(range(50))
    def paths(a, b, offset=0, ic=.03):
        def leg(level, start, rank):
            return dict(schedule=dates, ic=pd.Series(rank,index=dates),
                        net=pd.Series(level,index=dates[start:start+43]))
        return {name:{k:leg(v,start,r) for k in (20,50)}
                for name,v,start,r in [('single',a,0,.03),('blend',b,offset,ic)]}
    root=paths(0.,0.)
    for layer in root.values():
        for basket in layer.values():
            basket["net"]=pd.Series(0.,index=dates)
    child=paths(.002,-.001,7)
    result=contrast(root,root,child)
    assert result['single']['20']['status']=='keep'
    assert result['blend']['20']['status']=='discard'
    assert result['matched']['20']['n_pairs']==36
    assert not result['matched']['20']['enough']
    assert result['matched']['20']['change']==pytest.approx(-.003)
    result=contrast(root,root,paths(.002,.003,ic=-.01))
    assert result['single']['50']['status']=='keep'
    assert result['blend']['50']['reason']=='ic_guard_failed'
    child=paths(-.002,.001)
    child['single'][20]['ic']=child['single'][20]['ic'].iloc[1:]
    result=contrast(root,root,child)
    assert result['single']['20']['status']=='insufficient'
    assert result['single']['50']['status']=='discard'
    assert result['blend']['20']['status']=='keep'
    assert 'root_net_delta' not in result['single']['20']


def test_fills_ties_prices_and_insufficient_breadth():
    dates=pd.date_range("2020-01-01",periods=21)
    v=pd.DataFrame(1.,index=dates,columns=range(51))
    zero=v*0
    d=dict(open=v,is_tradable=v,flag_limit_up=zero.copy(),flag_limit_down=zero.copy())
    d['flag_limit_up'].iloc[1,0]=1
    d['flag_limit_down'].iloc[10,49]=1
    d['flag_limit_down'].iloc[15,1]=1
    score=v.copy()
    score.iloc[15,49:]=np.nan
    y=v*.01
    y.iloc[0,0]=np.nan
    z=SimpleNamespace(labels={5:y},test=d,schedule=dates[:-5:5].strftime('%Y-%m-%d'))
    twenty=returns(score,z,20)
    pd.testing.assert_series_equal(twenty,simulate(score,d,y)[0])
    fifty=returns(score,z,50)
    assert len(twenty)==3 and len(fifty)==1
    assert fifty.iloc[0]==pytest.approx((.01-BUY-1.01*SELL)*49/50)
    check_path(fifty,fifty.to_dict())
    with pytest.raises(ValueError):
        check_path(fifty,{})


def test_study_binding_and_invalid_evidence(tmp_path):
    d=tmp_path/'autoresearch_v2_example'
    assert read_review(d,'T') is None
    data=dict(id=d.name,schema=SCHEMA,tail="T",rows={})
    path=review_file(d)
    path.parent.mkdir()
    body=dict(data=data,digest=digest(data))
    path.write_text(json.dumps(body))
    assert read_review(d,'T')==data
    assert 'error' in read_review(d,'OTHER')
    data['rows']['tampered']={}
    path.write_text(json.dumps(body))
    assert 'error' in read_review(d,'T')
    path.write_text('{')
    assert 'error' in read_review(d,'T')

