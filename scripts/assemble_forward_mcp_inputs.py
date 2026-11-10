"""Compose MCP-first materials and publish only a qualified price candidate."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.forward_daily_service import checked_active,now,exclusive
from certalpha.forward_mixed_inputs import build
from certalpha.forward_mcp_daily import version
from certalpha.forward_signal_timing import market_day


def main():
    p=argparse.ArgumentParser();p.add_argument('--active',type=Path,required=True);a=p.parse_args()
    _,_,campaign,contract=checked_active(a.active);day=market_day(contract,now())
    with exclusive(campaign/'mcp_assembly.lock') as acquired:
        if not acquired:print('ANOTHER_MCP_ASSEMBLY_RUNNING');return 2
        out=campaign/'mcp_assembled'/day/('attempt_'+str(time.time_ns()))
        before=version(campaign,day)
        result=build(campaign,ROOT/'data_csmar',day,out,warmup=contract['warmup_sessions'])
        temp=out.parent/'latest.tmp';temp.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8');os.replace(temp,out.parent/'latest.json')
        if version(campaign,day)==before:
            marker=out.parent/'blocked_version.json'
            marker.write_text(json.dumps(dict(version=before)),encoding='utf-8')
        if result.get('bundle'):
            target=campaign/'price_candidates'/day;target.mkdir(parents=True,exist_ok=True)
            temp=target/'latest.tmp';temp.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8');os.replace(temp,target/'latest.json')
        print(json.dumps(result,ensure_ascii=False));return 0 if result.get('bundle') else 2


if __name__=='__main__':raise SystemExit(main())
