"""Run the workspace UI against the research API without changing existing schedulers."""
from argparse import ArgumentParser
from http.server import ThreadingHTTPServer

import workspace_server as ws


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--port", type=int, default=8626)
    parser.add_argument("--dist", default="dist")
    args = parser.parse_args()
    root = (ws.PKG_ROOT / "webapp-ui").resolve()
    ws.DIST_DIR = (root / args.dist).resolve()
    if ws.DIST_DIR.parent != root or not (ws.DIST_DIR / "index.html").is_file():
        parser.error("expected a built webapp under webapp-ui")
    ws.Handler.runner = ws.ResearchRunner()
    with ThreadingHTTPServer(("127.0.0.1", args.port), ws.Handler) as server:
        server.serve_forever()
