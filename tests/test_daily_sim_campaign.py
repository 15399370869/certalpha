from datetime import timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from certalpha import daily_sim_campaign as campaign


def panel(end='2023-08-31'):
    dates=pd.bdate_range(end=end,periods=80);codes=['000001','600036']
    close=pd.DataFrame(np.arange(160).reshape(80,2)+100.,index=dates,columns=codes)
    return pd.concat({'close':close,'open':close,'volume':close*1000,'universe_member':close>0},axis=1)


def test_all_fixed_candidate_features_are_prefix_invariant():
    data=panel()
    for spec in [campaign.BASELINE]+campaign.CANDIDATES:
        full=campaign.scores(data,spec)
        cut=data.index[-8]
        pd.testing.assert_frame_equal(full.loc[:cut],campaign.scores(data.loc[:cut],spec),check_exact=True)
    assert len(campaign.CANDIDATES)==8


def test_first_observation_never_backdates_stale_signal(tmp_path):
    path=tmp_path/'panel.parquet';panel().to_parquet(path)
    r=campaign.capture_now(tmp_path/'capture',path)
    assert r['market_date_max']=='2023-08-31'
    assert not r['historical_arrival_time_inferred']
    assert r['signal_status']=='NO_ACTIVE_ROSTER'
    assert campaign.capture_now(tmp_path/'capture',path)==r
    assert not (tmp_path/'capture/signals').exists()


def test_empty_confirmed_roster_cannot_start_observation(tmp_path):
    d=campaign.save_new(tmp_path/'design.json',campaign.design())
    campaign.save_new(tmp_path/'screen.json',{'design_sha256':d['sha256'],'selected_ids':[],'results':{}})
    with pytest.raises(ValueError,match='no candidate passed'):
        campaign.register_roster(tmp_path/'forward',tmp_path/'design.json',tmp_path/'screen.json')
    assert not (tmp_path/'forward/contract.json').exists()


def test_live_label_receipts_record_computation_now_and_keep_missing_values(tmp_path,monkeypatch):
    class Clock:
        @classmethod
        def now(cls,tz=None):
            return pd.Timestamp('2026-10-30T16:00:00+08:00').to_pydatetime().astimezone(timezone.utc)
    monkeypatch.setattr(campaign,'datetime',Clock)
    data=panel('2026-10-30');source=tmp_path/'current.parquet';data.to_parquet(source)
    original=tmp_path/'original.parquet';data.iloc[:-8].to_parquet(original)
    root=tmp_path/'capture';repo=Path(campaign.__file__).resolve().parents[1]
    c=campaign.save_new(tmp_path/'contract.json',{'first_signal_date':'2026-10-01','baseline':campaign.BASELINE,
       'candidates':[],'forward':{'label_horizon_sessions':5},
       'code_files_sha256':{str(p.relative_to(repo)):campaign.sha(p) for p in sorted((repo/'certalpha').rglob('*.py'))}})
    oldday=str(data.index[-10].date())
    campaign.save_new(root/'signals'/f'{oldday}.json',{'contract_sha256':c['sha256'],
       'recorded_at_utc':oldday+'T08:00:00+00:00','signal_date':oldday,
       'source_snapshot':str(original),'source_sha256':campaign.sha(original),
       'scores':{'baseline_reversal_5':{'000001':1.}}})
    # Missing label exit price remains a missing label receipt.
    data.at[data.index[-5],('close','000001')]=np.nan;data.to_parquet(source)
    r=campaign.capture_now(root,source,contract_path=tmp_path/'contract.json')
    assert r['signal_status']=='SAVED_CURRENT_DAY' and r['new_label_receipts']==1
    label=campaign.verified(next((root/'label_receipts').glob('*.json')))
    assert label['label'] is None and label['value_status']=='missing'
    assert label['computed_at']==r['observed_at_utc'] and label['backdated'] is False


def test_design_does_not_require_broker_account_or_positive_baseline():
    d=campaign.design()
    assert d['forward']['signal_sessions']==126
    assert 'before investor-specific' in d['assumptions']['utility_tax_scope']
    assert d['missing_corporate_action'].startswith('whole paired evaluation insufficient')
