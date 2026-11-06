"""One D2 close update with a lock, receipts, data checks and atomic publication."""
import argparse,json,os,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
from scripts.collect_hithink_d2_increment import MCP,save
from certalpha.hithink_increment import envelope
from scripts.publish_d2_indicators import publish

def run(a):
    base=a.root/'certalpha_runs/d2_indicators';base.mkdir(parents=True,exist_ok=True)
    lock=base/'daily.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('another D2 update owns daily.lock; inspect process before removing')
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=base/'daily_runs'/stamp;out.mkdir(parents=True)
    receipt=dict(started_at=datetime.now(timezone.utc).isoformat(),status='RUNNING')
    try:
        now=datetime.now(ZoneInfo('Asia/Singapore'));today=now.date().isoformat()
        end=today if now.hour>=16 else (pd.Timestamp(today)-pd.Timedelta(days=1)).date().isoformat()
        result=MCP('a-share-index').call('get_a_share_index_prices_historical',dict(thscode='000300.SH',interval='1d',
            start=int(pd.Timestamp('2024-01-01',tz='Asia/Shanghai').timestamp()*1000),
            end=int((pd.Timestamp(end,tz='Asia/Shanghai')+pd.Timedelta(hours=23,minutes=59)).timestamp()*1000)))
        body=envelope(result);items=body['data']['item']
        if not items:raise ValueError('index calendar empty')
        dates=pd.to_datetime([r['date_ms'] for r in items],unit='ms',utc=True).tz_convert('Asia/Shanghai')
        asof=dates.max().date().isoformat();receipt['asof']=asof
        if asof>end or asof<str((pd.Timestamp(end)-pd.Timedelta(days=10)).date()):raise ValueError('index calendar stale or future dated')
        if (base/'active.json').exists():
            current=json.loads((base/'active.json').read_text(encoding='utf-8'))
            report=json.loads((base/current['latest']['path']).read_text(encoding='utf-8'))
            if report['scope']['latest_input']>=asof:
                receipt['status']='UP_TO_DATE';return receipt
        def command(module,*args):
            log=out/(module.rsplit('.',1)[-1]+'.log')
            with log.open('w',encoding='utf-8') as stream:
                subprocess.run([sys.executable,'-B','-m',module,*map(str,args)],cwd=Path(__file__).resolve().parents[1],
                    stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=3600,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        capture=out/'capture'
        command('scripts.collect_hithink_d2_increment','--plan',a.plan,'--out',capture,'--start','2024-01-01','--end',asof)
        save(capture/'index_calendar.json',result)
        package=out/'indicators'
        command('scripts.build_d2_indicator_package','--root',a.root,'--inputs',a.inputs,'--roster',a.roster,
                '--protocol',a.protocol,'--source','hithink','--capture',capture,'--start',a.metrics_start,'--end',asof,'--out',package)
        publish(a.root,package,a.historical,a.ledger,asof)
        receipt['status']='PUBLISHED';return receipt
    except Exception as exc:
        receipt.update(status='FAILED',error_type=type(exc).__name__,reason=str(exc));raise
    finally:
        receipt['ended_at']=datetime.now(timezone.utc).isoformat()
        (out/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
        (base/'daily_latest.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
        lock.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path)
    keys=('root','plan','inputs','roster','protocol','historical','ledger')
    for n in keys:p.add_argument('--'+n,type=Path)
    p.add_argument('--metrics-start',default='2026-08-01');a=p.parse_args()
    if a.config:
        config=json.loads(a.config.read_text(encoding='utf-8'))
        for n in keys:setattr(a,n,Path(config[n]))
        a.metrics_start=config.get('metrics_start',a.metrics_start)
    if any(getattr(a,n) is None for n in keys):p.error('all runtime paths or --config are required')
    print(json.dumps(run(a),ensure_ascii=False))
