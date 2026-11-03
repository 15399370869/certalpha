"""Daily bounded B refresh; observer code only, never frozen research changes."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    for script in ['line_b_authority_probe.py','line_b_supplier_semantics_probe.py','line_b_finalize_authoritative.py']:
        subprocess.run([sys.executable,str(ROOT/'scripts'/script)],cwd=ROOT,check=True)
