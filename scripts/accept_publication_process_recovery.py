"""Kill a real child immediately after the first publication write and recover."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.local_publication import write,read,publish,recover
if '--crash-child' in sys.argv:
    import os
    out=Path(sys.argv[-1])
    publish(out/'journal.json',[(out/'account.json',{'version':'new'}),(out/'latest.json',{'version':'new'})],fault=lambda _:os._exit(73))
else:
    out=ROOT/'certalpha_runs/optimization_publication_v1/process_recovery';out.mkdir(parents=True,exist_ok=False)
    write(out/'account.json',{'version':'old'});write(out/'latest.json',{'version':'old'})
    proc=subprocess.run([sys.executable,__file__,'--crash-child',str(out)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    before={k:read(out/(k+'.json')) for k in ['account','latest','journal']}
    assert proc.returncode==73 and before['account']['version']=='new' and before['latest']['version']=='old'
    assert recover(out/'journal.json')
    after={k:read(out/(k+'.json')) for k in ['account','latest','journal']}
    assert after['account']['version']==after['latest']['version']=='old'
    write(out/'report.json',{'status':'PASS','child_exit':73,'before_recovery':before,'after_recovery':after,
                           'scope':'actual publication module, isolated test pointer files'})
    print(json.dumps({'status':'PASS','child_exit':73,'recovered_versions':['old','old']}))
