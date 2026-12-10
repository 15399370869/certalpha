"""Compose MCP-first materials and publish only a qualified price candidate."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.forward_daily_service import checked_active,now,exclusive
from certalpha.forward_mixed_inputs import build
from certalpha.forward_mcp_daily import version
from certalpha.forward_signal_timing import market_day


def main():
    p=argparse.ArgumentParser();p.add_argument('--active',type=Path,required=True)
    p.add_argument('--historical-evidence',type=Path);p.add_argument('--recent-halts',type=Path)
    p.add_argument('--reference-report',type=Path)
    p.add_argument('--volume-max-relative-error',type=float);p.add_argument('--batched-preclose-report',type=Path);a=p.parse_args()
    _,_,campaign,contract=checked_active(a.active);day=market_day(contract,now())
    with exclusive(campaign/'mcp_assembly.lock') as acquired:
        if not acquired:print('ANOTHER_MCP_ASSEMBLY_RUNNING');return 2
        out=campaign/'mcp_assembled'/day/('attempt_'+str(time.time_ns()))
        scoped=any(x is not None for x in (a.historical_evidence,a.recent_halts,a.reference_report,a.volume_max_relative_error,a.batched_preclose_report))
        before=None if scoped else version(campaign,day)
        data_dir=ROOT/'data_csmar'
        csmar_sources=[]
        receipt=campaign/'csmar_action_sources'/day/'latest.json'
        if receipt.exists():
            from certalpha.forward_daily_service import sha
            csmar=json.loads(receipt.read_text('utf-8'))
            if csmar['day']!=day or any(sha(Path(path))!=digest for path,digest in csmar['sha256'].items()):
                raise ValueError('CSMAR receipt binding invalid')
            csmar_sources=csmar['sources']
            if set(csmar_sources)-csmar['sha256'].keys():
                raise ValueError('CSMAR action sources are unbound')
            if csmar.get('data_dir'):
                data_dir=Path(csmar['data_dir'])
        result=build(campaign,data_dir,day,out,historical_evidence=a.historical_evidence,
                     recent_halts=a.recent_halts,reference_report=a.reference_report,
                     volume_max_relative_error=a.volume_max_relative_error,batched_preclose_report=a.batched_preclose_report,
                     warmup=contract['warmup_sessions'],csmar_action_paths=csmar_sources)
        temp=out.parent/'latest.tmp';temp.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8');os.replace(temp,out.parent/'latest.json')
        if not scoped and version(campaign,day)==before:
            marker=out.parent/'blocked_version.json'
            marker.write_text(json.dumps(dict(version=before)),encoding='utf-8')
        elif scoped:
            (out.parent/'blocked_version.json').unlink(missing_ok=True)
        if result.get('bundle'):
            target=campaign/'price_candidates'/day;target.mkdir(parents=True,exist_ok=True)
            temp=target/'latest.tmp';temp.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8');os.replace(temp,target/'latest.json')
        print(json.dumps(result,ensure_ascii=False));return 0 if result.get('bundle') else 2


if __name__=='__main__':raise SystemExit(main())
