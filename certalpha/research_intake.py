"""Hypothesis-first admission for prospective batches; no automatic paper approval."""
import json
from pathlib import Path
from .evaluation_protocol import content_hash
from .knowledge_model import validate_knowledge_model
from .factor_search.static_checks import static_check

def validate_candidate(candidate, hypothesis):
    check=static_check(candidate['expression'])
    if not check['ok']:
        raise ValueError('formula static rejection: '+str(check['reason']))
    required=('mechanism','prediction','observables','failure_conditions','scope')
    if any(not hypothesis.get(k) for k in required):
        raise ValueError('incomplete economic hypothesis')
    body={k:v for k,v in hypothesis.items() if k!='sha256'}
    if hypothesis.get('sha256')!=content_hash(body) or candidate.get('hypothesis_sha256')!=hypothesis['sha256']:
        raise ValueError('hypothesis binding mismatch')
    report=validate_knowledge_model(candidate.get('knowledge_model',{}),expression=candidate['expression'])
    if not report['ok']:
        raise ValueError('knowledge provenance rejected: '+str(report['errors']))
    # Paper candidates need the existing full confirmation review flow. This
    # prospective intake does not accept untrusted caller-supplied review flags.
    kinds={c['claim_type'] for c in candidate['knowledge_model']['claims']}
    if kinds-{'AI_HYPOTHESIS','SYSTEM_ADAPTATION'}:
        raise ValueError('paper-backed candidate requires independently reviewed confirmation contract')
    if candidate.get('evidence_level')!='E1' or candidate.get('implementation_type')!='AI 自主假设':
        raise ValueError('unsupported evidence promotion')
    if candidate.get('direction') not in (-1,1):
        raise ValueError('direction must be frozen')
    return report

def validate_roster(roster):
    candidates=roster.get('candidates',[])
    ids=[c['candidate_id'] for c in candidates]
    if not ids or len(set(ids))!=len(ids) or ids!=roster.get('candidate_ids'):
        raise ValueError('empty, duplicate or mismatched candidate roster')
    for candidate in candidates:
        path=Path(candidate['hypothesis_path'])
        hypothesis=json.loads(path.read_text(encoding='utf-8'))
        validate_candidate(candidate,hypothesis)
        if hypothesis['registered_at_utc']>=candidate['compiled_at_utc']:
            raise ValueError('hypothesis must be persisted before formula compilation')
    return True
