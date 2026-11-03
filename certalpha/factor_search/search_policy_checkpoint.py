"""Load observed local optimizer weights without importing audit/test feedback."""
from __future__ import annotations
import json
from pathlib import Path
from copy import deepcopy
from .search_control import Controller
from certalpha.public_factor_catalog import file_sha

def load_policy(campaign, *, report_sha256, policy_rel, seed, arm, budget, expected_scope):
    root=Path(campaign).resolve();report_path=root/'report.json'
    if file_sha(report_path)!=report_sha256:raise ValueError('campaign report hash mismatch')
    report=json.loads(report_path.read_text(encoding='utf-8'))
    def read_bound(rel):
        p=(root/rel).resolve()
        if not p.is_relative_to(root) or rel not in report['artifacts'] or file_sha(p)!=report['artifacts'][rel]:raise ValueError('checkpoint artifact changed')
        return json.loads(p.read_text(encoding='utf-8'))
    contract=read_bound('00_registered_run.json')
    scope={k:contract[k] for k in ('windows','stocks','data_manifest_sha256')}
    if scope!=expected_scope:raise ValueError('scope changed; no implicit cross-window policy transfer')
    templates=read_bound('selected_templates.json');saved=read_bound(policy_rel)
    if saved['arm']!=arm:raise ValueError('policy arm mismatch')
    config=contract['config'];controller=Controller(templates,seed,arm,budget,config['batch_size'],config['lineage_cap'])
    if set(saved['economic_rewards'])!=set(controller.values):raise ValueError('lineages changed')
    controller.values=deepcopy(saved['economic_rewards'])
    for key,rows in saved['parameter_observations'].items():controller.tpe.obs[key]=deepcopy(rows)
    # New run gets a new budget and lineage counts; weights alone are transferred.
    return controller,{'source_policy':policy_rel,'report_sha256':report_sha256,'scope':scope,
        'restored_economic_observations':sum(map(len,controller.values.values())),
        'audit_feedback_loaded':False,'new_budget':budget,'llm_weights_updated':False}
