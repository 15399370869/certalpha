"""Manual daily check after importing new CSMAR data. No market downloader."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from certalpha.paper_trading import api_request
if __name__=='__main__':
    failed=False
    for account in api_request('list',None)['accounts']:
        try: print(json.dumps({'id':account['id'],**api_request('advance',account['id'])},ensure_ascii=False))
        except Exception as exc:
            failed=True; print(json.dumps({'id':account['id'],'status':'BLOCKED','error':str(exc)},ensure_ascii=False))
    raise SystemExit(1 if failed else 0)
