"""Prepared-input D2 prefix replay in a manifest-only, network-disabled worker.

This does not certify raw ingestion, PIT, formula construction or actual fills.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import ctypes
import sys
import numpy as np
import pandas as pd


def require(condition, message):
    if not condition: raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); root = Path(__file__).resolve().parent
    manifest = json.loads((root/'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        require(hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, 'bundle tampering: '+name)
    spec = importlib.util.spec_from_file_location('frozen_learning', root/'d2_factor_learning.py')
    learn = importlib.util.module_from_spec(spec); spec.loader.exec_module(learn)
    metadata = json.loads((root/'input_manifest.json').read_text())
    with np.load(root/'panels.npz', allow_pickle=False) as source:
        pack = {k:source[k] for k in source.files}
    records = []
    for path in sorted((root/'models').glob('*.json')):
        model = json.loads(path.read_text())
        require(model['code_sha256'] == learn.model_digest(), 'frozen learner mismatch')
        require(model['feature_contract_sha256'] == metadata['feature_contract_sha256'], 'feature contract mismatch')
        dates = pack['dates'].tolist(); end = dates.index(model['outer_end'])+1
        start = dates.index(model['outer_start']); cols = [pack['stocks'].tolist().index(c) for c in model['stocks']]
        x = pack['x'][:,cols].copy()
        for j in range(x.shape[-1]): x[:,:,j] = learn.rank_panel(x[:,:,j])
        eligibility = pack['eligible'][:,cols]; states = pack['states']
        def infer(xx, ee, ss):
            return learn.predict_fold(model,xx[start:end],ee[start:end],ss[start:end])
        baseline, choices = infer(x,eligibility,states)
        changed = x.copy(); changed[end:] = 1e6
        ee = eligibility.copy(); ee[end:] = False
        ss = states.copy(); ss[end:] = -1e6
        for xx,e,s in [(changed,ee,ss),(x[:end],eligibility[:end],states[:end])]:
            predictions, decisions = infer(xx,e,s)
            require(choices == decisions, 'policy state changed')
            for key in baseline: np.testing.assert_array_equal(predictions[key], baseline[key])
        zero = np.zeros_like(baseline['policy_blend']); missing = np.full_like(zero,np.nan)
        np.testing.assert_array_equal(learn.research_returns(baseline['policy_blend'],zero)['weights'],
                                      learn.research_returns(baseline['policy_blend'],missing)['weights'])
        records.append({'model':path.name, 'future_perturbation':True,'truncation':True,'target_selection':True})
        print('PASS '+path.name, flush=True)
    # Preselected cell only: refit inner experts, policy and final experts from
    # original, future-perturbed and truncated prepared inputs.
    selected = json.loads((root/'models/p101_s17_f0.json').read_text())
    cols = [pack['stocks'].tolist().index(c) for c in selected['stocks']]
    x = pack['x'][:,cols].copy()
    for j in range(x.shape[-1]): x[:,:,j] = learn.rank_panel(x[:,:,j])
    y = learn.rank_panel(pack['y'][:,cols]); r = pack['returns'][:,cols]
    e = pack['eligible'][:,cols]; s = pack['states']; stop = selected['training_end_exclusive']
    def fit(xx,yy,rr,ee,ss):
        return learn.fit_fold(xx,yy,rr,ee,ss,stop,metadata['public_count'],17,selected['config'])
    fitted = fit(x,y,r,e,s)
    altered = [v.copy() for v in [x,y,r,e,s]]
    for value in altered: value[stop:] = False if value.dtype == bool else 987654
    require(fitted == fit(*altered), 'future data changed fitted state')
    require(fitted == fit(*[v[:stop] for v in [x,y,r,e,s]]), 'truncation changed fitted state')
    print('PASS preselected training cell p101_s17_f0', flush=True)
    # A native syscall must also fail to read a host-only cache absent from mounts.
    libc = ctypes.CDLL(None); libc.open.argtypes=[ctypes.c_char_p,ctypes.c_int];libc.open.restype=ctypes.c_int
    require(libc.open(b'/host_future_cache.parquet',0) == -1, 'host cache visible')
    try:
        (root/'forbidden.tmp').write_text('forbidden')
    except OSError: readonly = True
    else: readonly = False
    require(readonly, 'input bundle writable')
    try:
        with socket.create_connection(('1.1.1.1',443),timeout=2): network_blocked=False
    except OSError: network_blocked=True
    require(network_blocked, 'network reachable')
    report = {'status':'PASS_PREPARED_INPUT_INFERENCE_PREFIX', 'models':records,
        'os_checks':{'host_cache_not_mounted':True,'input_readonly':readonly,'network_unreachable':network_blocked},
        'manifest_sha256':hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
        'scope':'prepared feature cube -> frozen expert/policy inference -> research target weights',
        'training_probe':{'cell':'p101_s17_f0','future_perturbation_equal':True,'truncation_equal':True,
                          'fitted_state_sha256':hashlib.sha256(json.dumps(fitted,sort_keys=True).encode()).hexdigest(),
                          'matches_original_platform_state':all(fitted[k] == selected[k] for k in fitted)},
        'raw_to_feature_certified':False,'all_training_cells_certified':False,'actual_fills_certified':False,
        'full_chain_no_lookahead_certified':False,'independent_effectiveness':False,
        'versions':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'torch':learn.torch.__version__}}
    (args.out/'report.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__': main()
