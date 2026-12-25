"""Check a real workspace record through the prompt and branch guard without sending data."""
import sys,json,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from certalpha.kb_indexer import build_profile
from certalpha.branch_memory import scope_key,select_cases,bind_branch
from certalpha.research_feedback import ResearchFeedback
from certalpha.llm_adapter import HypothesisAgent
def check(history, parent, out):
    profile=build_profile(history_path=str(history));key=scope_key('csmar','hs300')
    rows=select_cases(profile,key,'2021-09-23','reversal')
    assert parent in [r['run_id'] for r in rows]
    assert parent not in [r['run_id'] for r in select_cases(profile,key,'2021-09-22','reversal')]
    assert parent not in [r['run_id'] for r in select_cases(profile,scope_key('csmar','zz1000'),'2021-09-23')]
    r=next(r for r in rows if r['run_id']==parent)
    raw=dict(expression=r['expression'].replace(',5)',',8)'),hypothesis='把短期反转窗口从5日改为8日，检验五日标签的排序稳定性。',economic_rationale='短期过度反应可能在稍长窗口反转；固定交易设计检验窗口变化。',
        params=dict(**r['design'],family='reversal',branch=dict(parent_run_id=parent,expected_metric={'icir':0.3},falsifier='探索段 ICIR 不高于 0.3 则未达到目标。')))
    class Local:
        def chat(self,system,user):
            assert parent in user and str(r['metrics']['rankic']) in user
            self.prompt_hash=hashlib.sha256(user.encode()).hexdigest()
            return json.dumps(raw,ensure_ascii=False)
    cli=Local();agent=HypothesisAgent(client=cli);agent.principle_gate=False
    agent._fetch_web_evidence=lambda *args:[];agent.scoped_memory=True;agent.branch_cases=rows
    agent.research_feedback=[ResearchFeedback(x['run_id'],expression=x['expression'],stage='prescreen',partition='exploration',scope=x['context'],metrics=x['metrics'],evidence_ids=[x['run_id']]) for x in rows]
    spec=agent.propose([],seq=1,data_source='csmar',target_family='reversal')
    record=dict(parent_run_id=parent,scope=r['context'],parent_metrics=r['metrics'],label_available=r['label_available'],
        eligible=len(profile['experiment_observations']),quarantined=len(profile['quarantined_observations']),total=profile['n_total_runs'],
        prompt_sha256=cli.prompt_hash,next_expression=spec.expression,branch=bind_branch(rows,spec.expression,spec.params),
        generator='controlled local reply, actual HypothesisAgent prompt and schema; no provider call, no child backtest',
        wrong_universe_excluded=True,premature_label_excluded=True)
    out.write_text(json.dumps(record,ensure_ascii=False,indent=2),'utf8')
if __name__=='__main__':check(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
