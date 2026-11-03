from pathlib import Path
import json,sys,threading,time,urllib.request,urllib.error
ROOT=Path(r'D:\Quantity Finance\ai挖掘因子\certalpha');sys.path.insert(0,str(ROOT))
from http.server import ThreadingHTTPServer
from scripts.workspace_server import Handler
from certalpha.online_shadow_web import detail

server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
base='http://127.0.0.1:'+str(server.server_port)
endpoint='/api/workspace/online-shadow/production_candidate_local'
def request(path,body=None,origin=True):
    headers={'Content-Type':'application/json'}
    if origin:headers['Origin']=base
    req=urllib.request.Request(base+path,data=json.dumps(body).encode() if body is not None else None,headers=headers)
    try:
        with urllib.request.urlopen(req,timeout=30) as r:return r.status,json.loads(r.read())
    except urllib.error.HTTPError as e:return e.code,json.loads(e.read())
try:
    status,before=request(endpoint);assert status==200 and before['runtime']['active_release']=='local_shadow_v1'
    denied,body=request(endpoint+'/advance',{'model_id':'malicious'});assert denied==400
    csrf,_=request(endpoint+'/advance',{},False);assert csrf==403
    accepted,submitted=request(endpoint+'/advance',{});assert accepted==202
    deadline=time.monotonic()+40
    while time.monotonic()<deadline:
        _,after=request(endpoint)
        if not after['running']:break
        time.sleep(.1)
    receipt=next(row for row in after['runs'] if row['run_id']==submitted['run_id'])
    assert receipt['status']=='PREDICTED'
    assert len(after['runtime']['jobs'])==1
    report={'status':'PASS','server_entry':'scripts.workspace_server.Handler (temporary loopback server)',
            'detail_get_status':status,'override_request_denied':denied,'missing_origin_denied':csrf,
            'advance_status':accepted,'worker_status':receipt['status'],'persisted_decisions':len(after['runtime']['jobs']),
            'production_use_allowed':False,'actual_http_request_tested':True,'broker_connected':False}
    out=ROOT/'certalpha_runs/engineering_local_v5';out.mkdir(parents=True,exist_ok=True)
    (out/'http_acceptance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True))
finally:server.shutdown();server.server_close()

