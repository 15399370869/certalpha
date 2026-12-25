"""Exercise the registered three-source account through the real HTTP handler."""
import json,sys,threading,time,urllib.request,urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from http.server import ThreadingHTTPServer
from scripts.workspace_server import Handler
server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
threading.Thread(target=server.serve_forever,daemon=True).start()
base='http://127.0.0.1:'+str(server.server_port)
endpoint='/api/workspace/online-shadow/three_source_raw_inference'
def request(path,body=None,origin=True):
    headers={'Content-Type':'application/json'}
    if origin:headers['Origin']=base
    req=urllib.request.Request(base+path,data=json.dumps(body).encode() if body is not None else None,headers=headers)
    try:
        with urllib.request.urlopen(req,timeout=30) as response:return response.status,json.loads(response.read())
    except urllib.error.HTTPError as exc:return exc.code,json.loads(exc.read())
try:
    status,before=request(endpoint);assert status==200
    denied,_=request(endpoint+'/advance',{'model_id':'override'});assert denied==400
    csrf,_=request(endpoint+'/advance',{},False);assert csrf==403
    accepted,submitted=request(endpoint+'/advance',{});assert accepted==202
    deadline=time.monotonic()+60
    while time.monotonic()<deadline:
        _,after=request(endpoint)
        if not after['running']:break
        time.sleep(.2)
    receipt=next(r for r in after['runs'] if r['run_id']==submitted['run_id'])
    assert receipt['status']=='PREDICTED'
    assert len(after['predictions'])==len(before['predictions'])==1
    result={'status':'PASS','GET':status,'override_denied':denied,'csrf_denied':csrf,'POST':accepted,
            'worker':receipt,'prediction_count_after_repeat':len(after['predictions']),'trading_authorized':False}
    (ROOT/'certalpha_runs/three_source_inference_v1/http_acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))
finally:server.shutdown();server.server_close()
