"""Export review-only version proposals from immutable paper account contracts."""
from certalpha.paper_trading import content_hash, fingerprint
from certalpha.multifactor_contract import direction_of, validate_factors


def draft(contract):
    source = {k: v for k, v in contract.items() if k != 'sha256'}
    if contract.get('schema') != 'paper-trading/v1' or content_hash(source) != contract.get('sha256'):
        raise ValueError('账户合同摘要或格式无效')
    sources = contract.get('research_sources') or []
    factors = [dict(f, direction=direction_of(f)) for f in contract['factors']]
    research = bool(sources) or contract.get('source_mode') == 'research'
    if research and len(sources) != len(factors):
        raise ValueError('缺少原研究来源')
    validate_factors(factors, signed_weights=not research)
    proposal = dict(name=contract['name'] + '（新版草案）',
                    universe=contract['universe'], history_start=contract['history_start'],
                    allocation=contract.get('allocation'), factors=factors,
                    source_mode='research' if research else 'custom',
                    research_references=sources, **contract['execution'])
    return dict(schema='paper-version-draft/v1', status='DRAFT_ONLY',
                original_id=contract['id'], original_contract_sha256=contract['sha256'],
                original_code_sha256=contract['code_sha256'], proposed_code_sha256=fingerprint(),
                original_anchor=contract['anchor'], new_anchor=None, proposal=proposal,
                review='仅供人工复核，未冻结。重新核验来源、方向、股票池、权益事件及新数据截止日后，方可另建账户。原账户资金、持仓和历史不迁移。')
