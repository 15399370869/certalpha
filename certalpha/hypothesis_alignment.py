"""Three-layer formula provenance; deterministic consistency is not entailment.

Reuses financial task-drift rules and the existing signed human-review ledger.
No model call and no approval flag supplied by the candidate is authoritative.
"""
import ast
import hashlib
import json

from .finance_nli import deterministic_task_drift
from .knowledge_model import (expression_node_inventory, validate_claim, read_claim_reviews,
    claim_review_key, _claim_review_event_authorization_trusted)
from .factor_search.static_checks import static_check, WINDOW_FUNCS


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
        separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def observed_expression(expression):
    nodes=expression_node_inventory(expression)
    ops=sorted(n['node_text'] for n in nodes if n['node_kind']=='operator')
    fields=sorted(n['node_text'] for n in nodes if n['node_kind']=='field')
    windows=[]
    for node in ast.walk(ast.parse(expression,mode='eval')):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in WINDOW_FUNCS|{'delay'}:
            arg=node.args[1] if node.func.id=='ts_quantile' else node.args[-1]
            windows.append({'operator':node.func.id,'bars':arg.value if isinstance(arg,ast.Constant) else None})
    lags={}
    def visit(node,lag=0):
        if isinstance(node,ast.Name) and node.id in fields:lags[node.id]=min(lags.get(node.id,lag),lag)
        if isinstance(node,ast.Call):
            extra=node.args[-1].value if isinstance(node.func,ast.Name) and node.func.id=='delay' and isinstance(node.args[-1],ast.Constant) and type(node.args[-1].value) is int else 0
            for arg in node.args:visit(arg,lag+extra)
        else:
            for child in ast.iter_child_nodes(node):visit(child,lag)
    visit(ast.parse(expression,mode='eval'))
    return dict(fields=fields,operators=ops,minimum_field_lag_bars=lags,windows=sorted(windows,key=lambda x:json.dumps(x,sort_keys=True)),
        sorting=('cross_sectional_and_time_series' if 'rank' in ops and 'ts_rank' in ops else
                 'cross_sectional' if 'rank' in ops else 'time_series' if 'ts_rank' in ops else 'none'))


def alignment_binding(card, units):
    # Bind every material statement, not just a canonical formula: a changed
    # proxy definition, time convention or source invalidates the old review.
    keys=('expression','factor_spec','formula_alignment','field_mapping','expected_sign','direction',
          'holding_horizon','economic_mechanism','falsification','risk_and_scope','labels')
    return digest({'card':{k:card.get(k) for k in keys},
                   'evidence':[vars(u) for u in units]})


def check_alignment(card, units, review_context=None):
    errors=[];changes=[];reviews=[]
    expr=card.get('expression') or (card.get('factor_spec') or {}).get('expression','')
    layers=card.get('formula_alignment')
    if not isinstance(layers,dict):layers={}
    paper=layers.get('paper_support');inference=layers.get('transfer_inference');impl=layers.get('implementation')
    paper=paper if isinstance(paper,list) else []
    inference=inference if isinstance(inference,dict) else {}
    impl=impl if isinstance(impl,dict) else {}
    if not paper:errors.append('paper_support_missing')
    for key in ('target_market','rationale','different_conditions'):
        if not inference.get(key):errors.append('transfer_inference.'+key+'_missing')
    if not isinstance(inference.get('changes'),list):errors.append('transfer_inference.changes_required')
    observed={}
    try:
        observed=observed_expression(expr)
        if not static_check(expr)['ok']:errors.append('expression_static_check_failed')
    except (ValueError,SyntaxError,IndexError,TypeError):errors.append('expression_invalid')
    if impl.get('expression')!=expr:errors.append('implementation.expression_mismatch')
    for key in ('fields','windows','sorting'):
        declared=impl.get(key);actual=observed.get(key)
        if key in ('fields','windows') and isinstance(declared,list):
            declared=sorted(declared,key=lambda x:json.dumps(x,sort_keys=True))
            actual=sorted(actual or [],key=lambda x:json.dumps(x,sort_keys=True))
        if declared!=actual or key not in impl:errors.append('implementation.'+key+'_mismatch')
    if impl.get('frequency') not in {'daily','weekly','monthly','quarterly'}:errors.append('implementation.frequency_invalid')
    if 'rank' in observed.get('operators',[]) and impl.get('signal_scope') not in {'cross_sectional','hybrid'}:
        errors.append('implementation.signal_scope_mismatch')
    timing=impl.get('timing') or {}
    if not isinstance(timing,dict):timing={}
    phase=timing.get('decision_at');lag=timing.get('execution_lag_bars')
    if phase not in {'before_open','after_close'}:errors.append('timing.decision_at_invalid')
    if type(lag) is not int or lag<0 or (phase=='after_close' and lag<1):errors.append('timing.execution_not_after_information')
    mapping=card.get('field_mapping') or []
    mapping=[m for m in mapping if isinstance(m,dict)] if isinstance(mapping,list) else []
    for field in observed.get('fields',[]):
        found=[m for m in mapping if m.get('project_field')==field]
        if len(found)!=1:errors.append('mapping.unique_required:'+field);continue
        row=found[0];field_lag=row.get('lag_bars');available=row.get('availability_phase')
        try:
            mapped=ast.parse(row.get('transformation',''),mode='eval').body
            if ast.dump(mapped) not in {ast.dump(n) for n in ast.walk(ast.parse(expr,mode='eval'))}:errors.append('mapping.transformation_not_in_expression:'+field)
            if field not in {n.id for n in ast.walk(mapped) if isinstance(n,ast.Name)}:errors.append('mapping.transformation_omits_field:'+field)
        except (SyntaxError,TypeError):errors.append('mapping.transformation_invalid:'+field)
        if available not in {'open','close','publication'}:errors.append('mapping.availability_phase:'+field)
        if type(field_lag) is not int or field_lag<0:errors.append('mapping.lag_bars:'+field)
        elif field_lag!=observed.get('minimum_field_lag_bars',{}).get(field):errors.append('mapping.declared_lag_mismatch:'+field)
        elif phase=='before_open' and available in {'close','publication'} and field_lag<1:errors.append('mapping.unavailable_at_decision:'+field)
        if available=='publication' and row.get('point_in_time') is not True:errors.append('mapping.publication_PIT_required:'+field)
    by_id={u.evidence_id:u for u in units}
    if len(by_id)!=len(units):errors.append('duplicate_evidence_id')
    referenced=[];bound_mappings=set()
    for source in paper:
        if not isinstance(source,dict):errors.append('paper_support_invalid');continue
        ident=source.get('evidence_id');referenced.append(ident);unit=by_id.get(ident)
        if unit is None:errors.append('unknown_evidence_id:'+str(ident));continue
        for key in ('market','sample_period','population','frequency'):
            if not source.get(key) or source[key]!=getattr(unit,key):errors.append('source_scope_mismatch:'+str(ident)+':'+key)
        if not source.get('mechanism'):errors.append('source_mechanism_missing:'+str(ident))
        if not isinstance(source.get('temporal_scales'),list) or not source['temporal_scales']:errors.append('source_temporal_scales_missing:'+str(ident))
        variables=source.get('variables')
        if not isinstance(variables,list) or not variables or any(not isinstance(v,dict) or not all(v.get(k) for k in ('name','definition','kind')) or v.get('kind') not in {'price','volume','fundamental','other'} for v in variables):
            errors.append('source_variable_definitions_missing:'+str(ident));variables=[]
        variables_by_name={v['name']:v for v in variables}
        for mapping_index,mapped in enumerate(mapping):
            if mapped.get('evidence_id') and mapped['evidence_id']!=ident:continue
            original=variables_by_name.get(mapped.get('paper_variable'))
            if original is None:continue
            bound_mappings.add(mapping_index)
            field=mapped.get('project_field')
            actual_kind='price' if field in {'open','high','low','close','vwap'} else 'volume' if field in {'volume','amount'} else 'other'
            if original['kind'] not in {'other',actual_kind}:
                changes.append(dict(rule_id='VARIABLE_PROXY_SUBSTITUTION',evidence_id=ident,
                    paper_variable=original['name'],paper_kind=original['kind'],project_field=field))
        if source.get('signal_scope') not in {'time_series','cross_sectional','hybrid'}:errors.append('source_signal_scope_missing:'+str(ident))
        target={**impl,'signal_scope':'cross_sectional' if 'rank' in observed.get('operators',[]) else impl.get('signal_scope','unspecified')}
        suffix={'daily':'d','weekly':'w','monthly':'m','quarterly':'q'}.get(impl.get('frequency'),'?')
        target['temporal_scales']=sorted({str(w['bars'])+suffix for w in observed.get('windows',[])}) or ['0'+suffix]
        for finding in deterministic_task_drift(expression=expr,paper_scope=source,implementation_spec=target):
            changes.append({**finding,'evidence_id':ident})
        if source.get('market')!=inference.get('target_market'):
            changes.append(dict(rule_id='MARKET_TRANSFER',evidence_id=ident,paper=source.get('market'),implementation=inference.get('target_market')))
        if source.get('frequency')!=impl.get('frequency'):
            changes.append(dict(rule_id='FREQUENCY_CHANGE',evidence_id=ident,paper=source.get('frequency'),implementation=impl.get('frequency')))
        if any(v.get('kind')=='fundamental' for v in variables) and set(observed.get('fields',[])) & {'open','high','low','close','vwap','volume','amount'}:
            changes.append(dict(rule_id='FUNDAMENTAL_TO_MARKET_PROXY',evidence_id=ident))
    for index,mapped in enumerate(mapping):
        if index not in bound_mappings:errors.append('mapping.paper_variable_unbound:'+str(mapped.get('project_field')))
    if set(referenced)!=set(by_id) or len(referenced)!=len(set(referenced)):errors.append('paper_support_coverage_mismatch')
    declared_changes=inference.get('changes',[])
    declared={c.get('rule_id') for c in (declared_changes if isinstance(declared_changes,list) else []) if isinstance(c,dict) and c.get('reason')}
    for item in changes:
        item['explicitly_disclosed']=item['rule_id'] in declared
        if not item['explicitly_disclosed']:errors.append('undisclosed_change:'+item['rule_id'])
    binding=alignment_binding(card,units)
    context=review_context if isinstance(review_context,dict) else {}
    claims=context.get('claims',[]);claims=claims if isinstance(claims,list) else []
    human=context.get('human_reviews') or {}
    if context.get('review_ledger'):
        try:human=read_claim_reviews(context['review_ledger'])['latest']
        except (OSError,ValueError,TypeError):human={};errors.append('review_ledger_invalid')
    covered=set();decisions=[]
    for claim in claims:
        if not isinstance(claim,dict):continue
        financial=claim.get('financial_nli')
        financial=financial if isinstance(financial,dict) else {}
        specification=financial.get('implementation_spec')
        specification=specification if isinstance(specification,dict) else {}
        if specification.get('alignment_sha256')!=binding:
            reviews.append({'ok':False,'errors':['review_binding_mismatch']});continue
        matches=[u for u in units if u.paper_id==claim.get('paper_id') and u.paper_sha256==claim.get('pdf_sha256') and u.quote==claim.get('quote')]
        if not matches:reviews.append({'ok':False,'errors':['review_evidence_mismatch']});continue
        event=human.get(claim_review_key(claim)) if isinstance(human,dict) else None
        if isinstance(event,dict) and _claim_review_event_authorization_trusted(event,claim):
            decisions.append(event.get('decision'))
        try:
            result=validate_claim(claim,page_stores=context.get('page_stores') or {},human_reviews=human,expression=expr)
        except (ValueError,TypeError,KeyError,AttributeError):result={'ok':False,'errors':['review_input_invalid']}
        reviews.append(result)
        if result.get('ok') and result.get('human_approval_trusted'):
            covered.update(u.evidence_id for u in matches)
    rejected='HUMAN_REJECTED' in decisions
    revision='NEEDS_REVISION' in decisions
    trusted=bool(units) and covered==set(by_id) and not errors and not rejected and not revision
    semantic_status=('HUMAN_REJECTED' if rejected else 'NEEDS_REVISION' if revision else
        'HUMAN_REVIEWED_SUPPORT' if trusted else 'PENDING_REVIEW')
    return dict(schema='hypothesis-formula-alignment/v1',binding_sha256=binding,layers=layers,observed=observed,
        structural_status='MISMATCH' if errors else 'CONSISTENT',errors=sorted(set(errors)),changes=changes,
        semantic_support_status=semantic_status,
        semantic_support_verified=trusted,review_reports=reviews,
        boundary='Static consistency does not prove textual entailment, actual data availability or factor profitability.')
