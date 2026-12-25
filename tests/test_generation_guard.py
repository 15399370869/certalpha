from pathlib import Path
import sys, json, unittest, copy
import numpy as np
import pandas as pd
from certalpha.generation_guard import bind_snapshot, check_candidate, verify_contract, REGISTRY
from certalpha.llm_adapter import HypothesisAgent
from certalpha.spec import FactorSpec


def panel():
    p = pd.DataFrame(1., index=pd.date_range('2020-01-01', periods=25),
                     columns=pd.MultiIndex.from_product([['close','volume','bps','amount','universe_member'], ['A','B']]))
    p['universe_member'] = True
    p['amount'] = np.nan
    return p


def payload(key='low_volume', expression='rank(-ts_mean(volume, 5))', w=5):
    return dict(hypothesis=REGISTRY[key][2].format(window=w),
                economic_rationale='待检验的行为假说，不声称独立有效。', expression=expression,
                params={'family':'volume', 'trading_design':{'schema':'trading-design/v1','label_horizon_days':5,'expected_holding_days':5,'rebalance_days':5,'signal_update_days':1,'smoothing':{'method':'none','window':1},'buffer':{'method':'none'},'cost_assumption_ref':'registered_execution_costs; unverified_until_ledger'}, 'direction_contract':{'hypothesis_key':key, 'window':w,'position_direction':1}}, kb_docs=[])


def spec(d):
    return HypothesisAgent(None)._spec_from_dict(d, 1, '20261103')


class ScriptedClient:
    model = 'test_fixture'
    def __init__(self, replies): self.replies=list(replies); self.calls=[]
    def chat(self, system, user):
        self.calls.append((system,user))
        return json.dumps(self.replies.pop(0), ensure_ascii=False)


class Tests(unittest.TestCase):
    def setUp(self): self.panel=panel(); self.c=bind_snapshot(self.panel)
    def check(self, d): return check_candidate(spec(d),self.c)
    def test_actual_fields(self):
        self.assertNotIn('amount',self.c['available_fields'])
        self.assertNotIn('universe_member',self.c['available_fields'])
    def test_object_numeric_values(self):
        self.assertIn('volume',bind_snapshot(self.panel.astype(object))['available_fields'])
    def test_numeric_strings_not_silently_cast(self):
        p=self.panel.copy();p['volume']=p['volume'].astype(str)
        self.assertNotIn('volume',bind_snapshot(p)['available_fields'])
    def test_missing_bps(self):
        c=bind_snapshot(self.panel.drop(columns='bps',level=0))
        r=check_candidate(spec(payload('price_to_book','rank(-bps/close)')),c)
        self.assertIn('MISSING_ACTUAL_FIELD',r['issues'])
    def test_original_wrong_value_sign(self):
        r=self.check(payload('price_to_book','rank(-bps/close)'))
        self.assertEqual(r['direction'],'CONTRADICTS_HYPOTHESIS')
    def test_correct_value_sign(self):
        self.assertEqual(self.check(payload('price_to_book','rank(bps/close)'))['status'],'GENERATION_CHECK_PASSED')
    def test_negative_book_value_domain(self):
        self.panel.loc[self.panel.index[0],('bps','A')]=-1
        r=check_candidate(spec(payload('price_to_book','rank(bps/close)')),bind_snapshot(self.panel))
        self.assertIn('POSITIVE_DOMAIN_UNPROVEN',r['issues'])
    def test_good_lowvolume(self):
        self.assertEqual(self.check(payload())['status'],'GENERATION_CHECK_PASSED')
    def test_bad_lowvolume(self):
        self.assertIn('DIRECTION_CONTRADICTION',self.check(payload(expression='rank(ts_mean(volume, 5))'))['issues'])
    def test_affine_equivalent(self):
        self.assertEqual(self.check(payload(expression='rank(1-ts_mean(volume,5))'))['status'],'GENERATION_CHECK_PASSED')
    def test_reversal_equivalent(self):
        self.assertEqual(self.check(payload('reversal','rank(-close/delay(close,3)+1)',3))['status'],'GENERATION_CHECK_PASSED')
    def test_reversal_wrong_equivalent(self):
        self.assertIn('DIRECTION_CONTRADICTION',self.check(payload('reversal','rank(close/delay(close,3)+1)',3))['issues'])
    def test_constant_cancellation(self):
        self.assertIn('DIRECTION_UNPROVEN',self.check(payload(expression='rank(ts_mean(volume,5)-ts_mean(volume,5))'))['issues'])
    def test_unproven_complex(self):
        self.assertIn('DIRECTION_UNPROVEN',self.check(payload(expression='rank(ts_mean(volume,5)*close)'))['issues'])
    def test_narrative_mismatch(self):
        d=payload();d['hypothesis']='成交量越高收益越高'
        self.assertIn('HYPOTHESIS_STATEMENT_MISMATCH',self.check(d)['issues'])
    def test_missing_declaration(self):
        d=payload();d['params']={}
        self.assertIn('DIRECTION_DECLARATION_REQUIRED',self.check(d)['issues'])
    def test_existing_family_gate_preserved(self):
        d=payload();d['params']['family']='fundamental'
        self.assertIn('MATH_OR_OPERATOR_ERROR',self.check(d)['issues'])
    def test_short_direction(self):
        d=payload();d['params']['direction_contract']['position_direction']=-1
        self.assertIn('UNSUPPORTED_TRADE_DIRECTION',self.check(d)['issues'])
    def test_lookahead_not_false_violation(self):
        r=self.check(payload());self.assertEqual(r['lookahead'],'NOT_RUN');self.assertEqual(r['issues'],[])
    def test_negative_delay(self):
        r=self.check(payload('momentum','rank(close/delay(close,-5)-1)'))
        self.assertNotEqual(r['status'],'GENERATION_CHECK_PASSED')
    def test_arity(self):
        self.assertIn('COMPILE_ERROR',self.check(payload(expression='rank(-ts_mean(volume,5),2)'))['issues'])
    def test_contract_tampering(self):
        c=copy.deepcopy(self.c);c['available_fields'].append('unknown')
        with self.assertRaises(ValueError):verify_contract(c)
    def test_data_drift(self):
        self.panel.loc[self.panel.index[0],('close','A')]=2
        with self.assertRaises(ValueError):verify_contract(self.c,self.panel)
    def test_window(self):
        d=payload(w=50)
        self.assertIn('INSUFFICIENT_WARMUP',self.check(d)['issues'])
    def test_revision_same_bound_context(self):
        bad=payload(expression='rank(ts_mean(volume,5))');good=payload()
        for candidate in (bad,good):
            candidate['params']['direction']=1
            candidate['params']['trading_design'].update(schema='trading-design/v2',
                selection={'method':'top_k','top_n':20,'weighting':'equal'})
        client=ScriptedClient([bad,good])
        a=HypothesisAgent(client,generation_contract=self.c);a._fetch_web_evidence=lambda q:[]
        out=a.propose([],1,data_source='csmar')
        self.assertEqual(len(client.calls),2);self.assertEqual(out.expression,payload()['expression'])
        self.assertIn('DIRECTION_CONTRADICTION',client.calls[1][1])
        self.assertEqual(client.calls[0][0],client.calls[1][0])
        self.assertEqual(len(a.last_generation_attempts),2)
    def test_no_unlimited_repair(self):
        bad=payload(expression='rank(ts_mean(volume,5))');client=ScriptedClient([bad,bad])
        a=HypothesisAgent(client,generation_contract=self.c);a._fetch_web_evidence=lambda q:[]
        with self.assertRaises(ValueError):a.propose([],1,data_source='csmar')
        self.assertEqual(len(client.calls),2)


if __name__=='__main__':unittest.main(verbosity=2)
