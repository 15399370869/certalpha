"""Rebuild the development rank snapshot from local records. No trials or network calls."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    from certalpha.history_signals import build
    from scripts.workspace_server import _history_rows
    print(json.dumps(build(_history_rows()),ensure_ascii=False))


if __name__=="__main__":
    main()
