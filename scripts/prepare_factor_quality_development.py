"""Bind existing 2022-2023 development evidence; never touch forward registries."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
from certalpha.daily_sim_campaign import save_new, verified, sha, BASELINE
from certalpha.industry_pit import industry_pit_asof
from certalpha.preprocessing import PreprocessingConfig
from certalpha.multifactor_portfolio import CombinationProtocol
from certalpha import dual_track


def prepare(source_root, output, classification='P0207'):
    root = Path(source_root).resolve(); out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = root/'certalpha_runs/remaining_conditions_20261029/prefix_v4/raw_panel.parquet'
    prior = root/'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1'
    source_files = [source, prior/'panel.parquet', prior/'actions.json', prior/'floor_registry.json', prior/'contract.json']
    industry_files = sorted((root/'data_csmar/STK_INDUSTRYCLASS').glob('*.parquet'))
    market_files = [p for year in (2021, 2022, 2023) for p in sorted((root/'data_csmar/TRD_Dalyr').glob(f'{year}_p*.parquet'))]
    if not industry_files or not market_files:
        raise ValueError('missing industry or market-value source')
    files = source_files+industry_files+market_files
    digests = {str(p): sha(p) for p in files}
    save_new(out/'source_receipt.json', {'source_sha256': digests,
        'scope': 'previously accessed development history; not independent historical data',
        'industry_semantics': classification+' asof ImplementDate; original announcement-arrival timestamps not observed',
        'market_value_semantics': 'CSMAR TRD_Dalyr.Dsmvosd thousands CNY multiplied by 1000 to CNY',
        'new_receipt_is_not_historical_availability_proof': True})
    contract = verified(prior/'contract.json')
    for p in (source, prior/'panel.parquet', prior/'actions.json', prior/'floor_registry.json'):
        if contract['files_sha256'].get(str(p)) != sha(p):
            raise ValueError('prior frozen source binding mismatch: '+str(p))
    panel = pd.read_parquet(source); panel.attrs.clear()
    codes = panel['close'].columns
    records = pd.concat([pd.read_parquet(p) for p in industry_files], ignore_index=True)
    subset = records.loc[records.IndustryClassificationID==classification]
    conflicts = subset.groupby(['Symbol','ImplementDate']).IndustryCode.nunique()
    if (conflicts>1).any():
        raise ValueError('conflicting industry records on identical effective date')
    industry, industry_diagnostics = industry_pit_asof(records, panel.index, list(codes), classification_id=classification)
    parts = []
    for p in market_files:
        frame = pd.read_parquet(p, columns=['Stkcd','Trddt','Dsmvosd'])
        frame['Stkcd'] = frame.Stkcd.astype(str).str.zfill(6)
        parts.append(frame.loc[frame.Stkcd.isin(codes)])
    market = pd.concat(parts, ignore_index=True)
    market['Trddt'] = pd.to_datetime(market.Trddt)
    if market.duplicated(['Stkcd','Trddt']).any():
        raise ValueError('duplicate market-value source rows')
    market['Dsmvosd'] = pd.to_numeric(market.Dsmvosd, errors='raise')*1000
    mv = market.pivot(index='Trddt',columns='Stkcd',values='Dsmvosd').reindex(index=panel.index,columns=codes)
    base = panel.loc[:, panel.columns.get_level_values(0).isin(['close','open','volume','amount','universe_member'])].copy()
    base = pd.concat([base,pd.concat({'industry':industry,'float_mv':mv},axis=1)],axis=1)
    base.to_parquet(out/'features_panel.parquet')
    for p, digest in digests.items():
        if sha(p) != digest:
            raise ValueError('source changed while assembling: '+p)
    active = panel['universe_member'].eq(True)
    save_new(out/'data_audit.json', {'industry':industry_diagnostics,
        'active_cells':int(active.sum().sum()),'industry_missing_active_cells':int((active & industry.isna()).sum().sum()),
        'mv_missing_active_cells':int((active & (~np.isfinite(mv) | (mv<=0))).sum().sum()),
        'feature_panel_sha256':sha(out/'features_panel.parquet'), 'source_vintages_verified':False})
    factors = [BASELINE, {'id':'reversal_20','kind':'reversal','window':20},
               {'id':'low_volatility_20','kind':'low_volatility','window':20},
               {'id':'low_volatility_60','kind':'low_volatility','window':60}]
    hypothesis = 'factor_quality_'+sha(out/'source_receipt.json')[:16]
    registry = out/'hypotheses.jsonl'
    dual_track.register_hypothesis({'title':'Preprocessing and combination comparison v1',
        'hypothesis':'Removing industry/size exposures may change within-industry information and net implementation value; no guaranteed improvement.',
        'exploration_budget':{'max_trials':21},'viewed_windows':['2021-11-01/2023-08-31 development history']},
        track='exploratory',hyp_id=hypothesis,registry_path=str(registry))
    manifest = {'schema':'certalpha.factor-quality-experiment/v1',
        'scope':{'type':'development_only','prior_exposure':'Previously used in development and factor selection; all comparisons conditional.',
                 'universe':'CSI300 historical membership, 377-security union; point-in-time active mask',
                 'data_version':sha(out/'source_receipt.json'),'label':'adjusted close(t+5)/adjusted open(t+1)-1',
                 'tax_scope':'gross dividends before investor-specific dividend tax'},
        'inputs':{'panel':str(out/'features_panel.parquet'),'execution_panel':str(prior/'panel.parquet'),
                  'actions':str(prior/'actions.json'),'registry':str(prior/'floor_registry.json')},
        'factors':factors,'preprocessing':{k:asdict(PreprocessingConfig(neutralization=k)) for k in ['raw','amount_proxy','industry','industry_size']},
        'start':'2022-02-07','end':'2023-08-31','horizon':5,'combination_start':'2022-08-08',
        'combination_factors':['reversal_20','low_volatility_20','low_volatility_60'],'combination_preprocessing':'raw',
        'combination':asdict(CombinationProtocol(min_factors=2,max_factor_weight=.7)),
        'combination_cases':{'equal':{'orthogonalization':'none','weighting':'equal'},
            'sequential_equal':{'orthogonalization':'sequential','weighting':'equal'},
            'symmetric_equal':{'orthogonalization':'symmetric','weighting':'equal'},
            'icir':{'orthogonalization':'none','weighting':'icir'},
            'max_icir':{'orthogonalization':'symmetric','weighting':'max_icir'}},
        'execution':{'top_n':30,'capital_cny':1000000.,'rebalance_days':5,'participation_rate':.01},
        'stress_scenarios':{'primary':{'extra_ticks':1,'capacity_fraction':.1,'max_buy_gap':.03},
                            'secondary':{'extra_ticks':2,'capacity_fraction':.1,'max_buy_gap':.03}},
        'baseline':'baseline_reversal_5__raw','hyp_id':hypothesis,'hyp_registry':str(registry)}
    with (out/'manifest.json').open('x',encoding='utf8') as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(str(out/'manifest.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source-root',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--classification', default='P0207', help='One explicit CSMAR taxonomy; never merge systems')
    args=parser.parse_args();prepare(args.source_root,args.output,args.classification)
