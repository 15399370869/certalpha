"""Single-use subprocess. No inherited ledger location and no API client."""
from pathlib import Path
import os
import re
import sys


def main():
    if len(sys.argv)!=3 or any(not re.fullmatch('[0-9a-f]{64}',v) for v in sys.argv[1:]):
        raise SystemExit('需要研究与试验的完整指纹')
    key,trial=sys.argv[1:]
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root))
    # Bind before any import of certalpha._paths. execute recomputes the trial
    # from verified local materials and refuses an inconsistent binding.
    os.environ['CERTALPHA_LOCKS']=str(root/'certalpha_runs/simulation_dashboard/iteration_trials'/trial/'ledger')
    from economic_iteration import execute
    print(execute(root,key)['state'])


if __name__=='__main__':
    main()
