"""The automatic producer reaches immutable capture without a hand-built inbox."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from certalpha import factor_forward_accounts as f
from certalpha import forward_market_inputs as market
from test_factor_forward_accounts import campaign, bundle, at


def test_collector_assembler_capture_report_and_replay(campaign,tmp_path,monkeypatch):
    path=f.ROOT/'scripts/factor_forward_daily.py'
    spec=importlib.util.spec_from_file_location('daily_under_test',path)
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    at(monkeypatch,'2022-01-04');calls=[]
    def run(command,**kwargs):
        script=Path(command[2]).name;calls.append(script)
        out=Path(command[command.index('--out')+1]);out.mkdir(parents=True,exist_ok=True)
        if script=='collect_shsz_current_states.py':
            for name in ['sh_main','sh_star','sz']:
                folder=out/name;folder.mkdir(exist_ok=True)
                cols=['A股代码','A股简称','A股上市日期'] if name=='sz' else ['证券代码','证券简称','上市日期']
                rows=[[str(i).zfill(6),'测试','2000-01-01'] for i in range(1,13)] if name=='sz' else []
                (folder/'data.json').write_text(f.dumps(dict(retrieved_at=f.clock().isoformat(),table=dict(columns=cols,data=rows))),encoding='utf-8')
                (folder/'success.json').write_text(f.dumps(dict(data_sha256=f.sha(folder/'data.json'))),encoding='utf-8')
        else:(out/'latest.json').write_text('{}')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(runner.subprocess,'run',run)
    def assemble(report,roster,csmar,out,**kwargs):
        assert Path(report).exists() and Path(roster).exists()
        Path(out).mkdir(parents=True)
        b=bundle(tmp_path,'2022-01-04');value=json.loads(b.read_text())
        for key in ['panel','roster','actions','action_coverage']:
            value[key]['path']=str((b.parent/value[key]['path']).resolve())
        for ref in value['source_files']:ref['path']=str((b.parent/ref['path']).resolve())
        # coverage source reference paths must match the relocated evidence.
        coverage=b.parent/'coverage.json';cov=json.loads(coverage.read_text());cov['source_files']=value['source_files']
        coverage.write_text(json.dumps(cov));value['action_coverage']['sha256']=f.sha(coverage)
        b.write_text(json.dumps(value));return dict(status='INPUT_ASSEMBLED',bundle=str(b))
    monkeypatch.setattr(market,'assemble',assemble)
    inbox=campaign/'inbox'
    result=runner.tick(campaign,inbox,tmp_path,True,tmp_path,30)
    assert calls==['collect_shsz_current_states.py','collect_forward_market.py']
    assert result['capture']['accounts']==2
    assert result['status']=='WAITING_FUTURE_EXECUTION_SESSION'
    assert Path(result['metrics']['path'],'metrics.csv').exists()
    again=runner.tick(campaign,inbox,tmp_path,True,tmp_path,30)
    assert again['capture']['status']=='IDENTICAL_REPLAY'
    assert calls.count('collect_forward_market.py')==1
