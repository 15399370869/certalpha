"""Local annual chart preview. No scheduler, account updates or provider setting changes."""
import sys
from pathlib import Path
from http.server import ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import workspace_server as ws

class Preview(ws.Handler):
    def _api_get(self,path,qs):
        if path in {"/api/workspace/market-tools","/api/workspace/market-tools/detail","/api/workspace/market-tools/annual-chart"}:
            return super()._api_get(path,qs)
        self._json({"error":"此预览仅提供行情工具"},404)
    def do_POST(self):
        if self.path == "/api/workspace/market-tools/annual-review":
            return super().do_POST()
        self._json({"error":"预览不修改工作台状态"},403)

if __name__=="__main__":
    import json
    reg=json.loads(ws.PROVIDERS_FILE.read_text(encoding="utf8")) if ws.PROVIDERS_FILE.is_file() else {}
    for name,p in reg.items():
        if not p.get("active"):
            continue
        ws._restore_provider_credentials({name:p})
        ws._bind_bai_startup_key({name:p},ws._load_bai_key_from_hermes_env())
        ws.Handler.llm_key=ws._PROVIDER_KEYS.get(name,"")
        ws.Handler.llm_settings.update(provider=name,endpoint=p.get("base_url"),model=p.get("model"))
        break
    ThreadingHTTPServer(("127.0.0.1",8619),Preview).serve_forever()
