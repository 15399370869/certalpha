"""Local public source inventories. No catalogue entry is a validated trading signal."""
import base64
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256, sha1
import io
import json
from pathlib import Path
import re
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
# Frozen releases share their run directory with the source workstation.
HOME = (ROOT/"certalpha_runs").resolve().parent if ROOT.name.startswith("certalpha_release_") else ROOT
STORE = HOME/".runtime"/"research_sources"
DOIS = {"PKU":"10.1287/mnsc.2023.4904","OSAP":"10.1561/104.00000112","JKP":"10.1111/jofi.13249"}
SOURCES = {
    "osapfile":"https://api.github.com/repos/OpenSourceAP/CrossSection/contents/SignalDoc.csv",
    "osaptree":"https://api.github.com/repos/OpenSourceAP/CrossSection/git/trees/master?recursive=1",
    "jkpbook":"https://api.github.com/repos/bkelly-lab/jkp-data/contents/src/jkp/data/resources/factor_details.xlsx",
}
GROUPS = ["动量","价值与成长","投资","盈利能力","无形资产","交易摩擦"]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(uuid4().hex+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def load(path, default):
    return json.loads(path.read_bytes()) if path.is_file() else default


def blob(raw):
    entry=json.loads(raw)
    b=base64.b64decode(entry["content"])
    if len(b)!=entry["size"] or sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=entry["sha"]:
        raise ValueError("Git blob mismatch")
    return b


def build(raw):
    import openpyxl
    tree=json.loads(raw["osaptree"])
    if tree["truncated"] or not re.fullmatch("[0-9a-f]{40}",tree["sha"]):
        raise ValueError("incomplete tree")
    if json.loads(raw["osapfile"])["sha"]!=next(i["sha"] for i in tree["tree"] if i["path"]=="SignalDoc.csv"):
        raise ValueError("OSAP versions disagree")
    files={Path(i["path"]).stem.lower():i["path"] for i in tree["tree"]
           if re.fullmatch(r"Signals/pyCode/(Predictors|Placebos)/[\w.-]+\.py",i["path"])}
    rows=[]
    def add(source,key,title,group,detail,url,**extra):
        rows.append(dict(source=source,id=source+":"+key,name=title,group=group,detail=detail,
                         doi=DOIS[source],url=url,**extra))
    for item in csv.DictReader(io.StringIO(blob(raw["osapfile"]).decode("utf-8-sig"))):
        key=item["Acronym"]
        code=files.get(key.lower())
        url="https://github.com/OpenSourceAP/CrossSection/blob/"+tree["sha"]+"/"+(code or "SignalDoc.csv")
        add("OSAP",key,item["LongDescription"],item["Cat.Economic"],
            " · ".join([item["Cat.Signal"],item["Authors"]+" "+item["Year"],item["Cat.Data"],item["Signal Rep Quality"]]),
            url,definition=item["Detailed Definition"],code=bool(code),sign=item["Sign"])
    book=openpyxl.load_workbook(io.BytesIO(blob(raw["jkpbook"])),read_only=True,data_only=True)
    data=iter(book["details"].values)
    fields=next(data)
    for vals in data:
        row=dict(zip(fields,vals))
        if row["abr_jkp"]:
            add("JKP",row["abr_jkp"],row["name_new"] or row["name"],row["group"],
                str(row["cite"] or "")+" · "+str(row["in-sample period"] or "期间未列"),
                "https://jkpfactors.com/data",sign=str(row["direction"] or ""),hxz=row["abr_hxz"])
    book.close()
    pku=load(ROOT/"profiles/free_research/pku_index.json",{})
    codes=Counter(r[3] for r in pku["rows"])
    for page,n,label,key in pku["rows"]:
        add("PKU",f"{page}.{n}",label+" / "+key,GROUPS[page-1],
            "北大异象组合 · 分组编号 "+str(n)+(" · 公开文件名冲突，需核对" if codes[key]>1 else ""),
            pku["source"].replace(".htm",f"_{page}.htm"),filekey=key)
    counts=Counter(r["source"] for r in rows)
    if len({r["id"] for r in rows})!=len(rows) or counts["JKP"]!=153 or counts["OSAP"]<300:
        raise ValueError("unexpected factor inventory")
    return dict(rows=rows,counts=counts,expected_pku=sum(pku["expected"]),collected=stamp(),
                raw_sha256={k:sha256(v).hexdigest() for k,v in raw.items()},
                pku_index_sha256=sha256((ROOT/"profiles/free_research/pku_index.json").read_bytes()).hexdigest())


def update(raw):
    data=build(raw)
    for key,content in raw.items():
        dest=STORE/"raw"/data["raw_sha256"][key]
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            dest.write_bytes(content)
    save(STORE/"catalog.json",data)
    return data["counts"]

def market_comparison(raw):
    """Describe overlapping monthly series only. Do not infer signals or annualize."""
    import pandas as pd
    import numpy as np
    frames=[]
    for region in ("chn","usa"):
        df=pd.read_parquet(io.BytesIO(raw[region]))
        if (not df.location.eq(region).all() or not df.freq.eq("monthly").all()
            or not df.weighting.eq("vw_cap").all() or df.duplicated(["name","date"]).any()):
            raise ValueError("unexpected JKP series")
        frames.append(df.set_index(["name","date"]).ret.rename(region))
    overlap=pd.concat(frames,axis=1,join="inner").replace([np.inf,-np.inf],np.nan).dropna()
    pairs={}
    for name,g in overlap.groupby(level=0):
        dates=g.index.get_level_values("date")
        pairs["JKP:"+name]=dict(start=str(dates.min())[:10],end=str(dates.max())[:10],months=len(g),
                                china=float(g.chn.mean()),usa=float(g.usa.mean()))
    expected={x["id"] for x in load(STORE/"catalog.json",{})["rows"] if x["source"]=="JKP"}
    if set(pairs)!=expected:
        raise ValueError("JKP market and characteristic IDs differ")
    hashes={}
    for k,b in raw.items():
        hashes[k]=sha256(b).hexdigest()
        (STORE/"raw"/hashes[k]).write_bytes(b)
    save(STORE/"markets.json",dict(pairs=pairs,sha256=hashes,collected=stamp(),method="monthly/vw_cap"))
    return len(pairs)
