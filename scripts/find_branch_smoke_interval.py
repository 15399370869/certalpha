"""Find a data-complete interval for integration testing, without scoring returns."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts._ws_run_factor import _real_panel,_resolve_universe_mask
def main():
    from certalpha.pit_data import _load_base_bundle
    b,_=_load_base_bundle(pd.Timestamp('2021-01-01'),pd.Timestamp('2021-12-31'),'hs300')
    m=b.universe_mask
    mask=m.reindex(index=b.close.index,columns=b.codes,fill_value=False)
    ok=((~mask)|(b.close[b.codes].notna() & b.open_[b.codes].notna())).all(axis=1)
    runs=[v.index for _,v in ok.groupby((ok!=ok.shift()).cumsum()) if v.iloc[0]]
    runs.sort(key=lambda idx:(-len(idx),idx[0]))
    r=runs[0];print(json.dumps(dict(start=str(r[0])[:10],end=str(r[-1])[:10],days=len(r),criterion='longest continuous complete member open/close coverage; engineering only')))
if __name__=='__main__':main()
