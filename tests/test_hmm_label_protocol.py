import copy
import numpy as np
from certalpha.hmm_label_protocol import rank_window, relabel, metric_cells

def window(counts):
    return dict(training_end='2020-01-01', train_sessions=252, v1_reason='通过',
                means=[[3,1,1],[2,1,1],[1,1,-1],[0,1,-1]],
                deviations=[[1,1,1]]*4, occupancy=counts, self_transition=[.8]*4)

def test_downgrade_and_causal_confirmation():
    fit=window([80,10,80,82])
    assert len(rank_window(copy.deepcopy(fit))[1])==3
    assert len(rank_window(window([10,112,110,20-1]))[1])==2
    rows=[dict(date=str(day), training_end=fit['training_end'],raw_probabilities=[.8,.1,.05,.05],
               mapping_status='MAPPED',state='趋势上涨') for day in range(3)]
    full, funnel=relabel(rows,[copy.deepcopy(fit)])
    prefix,_=relabel(rows[:1],[copy.deepcopy(fit)])
    assert full[:1]==prefix
    assert full[0]['confirm_reason']=='连续确认不足'
    assert full[1]['label_level']==3
    assert funnel['v2']['soft_days']==3
    assert all(abs(sum(row['posterior_4'].values())-1)<1e-12 for row in full)

def test_weighted_ic_and_effective_sample_gate():
    values=np.array([[.1],[.3],[np.nan]])
    weights=np.array([.75,.25,1])
    boot=np.ones((40,3))
    cell=metric_cells(values,weights,boot,1)[0]
    assert np.isclose(cell['rankic'],.15)
    assert np.isclose(cell['effective_days'],1.6)
    assert np.allclose(cell['rankic_interval'],[.15,.15])
    assert metric_cells(values,weights,boot,2)[0]['rankic'] is None

