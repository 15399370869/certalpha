"""Restore only dates for the exact registered inline-string XLSX export."""
import argparse
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from xml.etree import ElementTree as ET
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.forecast_dates import publish, digest


def rows(archive, member):
    # The registered workbook uses inline strings. Check headers and reject unknown layouts.
    with zipfile.ZipFile(io.BytesIO(archive.read(member))) as book, book.open("xl/worksheets/sheet1.xml") as xml:
        for line in xml:
            if not line.startswith(b'<c r="A'):
                continue
            number = int(re.match(rb'<c r="A([0-9]+)"',line)[1])
            if number in (2,3):
                continue
            # Parse the first ten cells without evaluating any worksheet expressions.
            head = line.split(b'<c r="K',1)[0].split(b'</row>')[0]
            cells = ET.fromstring(b"<row>"+head+b"</row>")
            if [c.get("r") for c in cells] != [x+str(number) for x in "ABCDEFGHIJ"]:
                raise ValueError("unsupported worksheet layout")
            vals = ["".join(c.itertext()) or None for c in cells]
            if number == 1:
                if vals!=["Stkcd","Rptdt","Fenddt","ReportID","DeclareDate","AnanmID","Ananm","InstitutionID","Brokern","Feps"]:
                    raise ValueError("unexpected header")
                continue
            yield vals


def recover(package):
    folder = ROOT/"data_csmar"
    packages = json.loads((folder/"source_packages.json").read_bytes())["packages"]
    key = digest(package)
    if not any(p["sha256"]==key and "分析师预测" in p["name"] for p in packages):
        raise ValueError("not the registered forecast archive")
    fields = ["Stkcd","Rptdt","Fenddt","ReportID","DeclareDate","AnanmID","InstitutionID","Feps"]
    parts = {}
    with zipfile.ZipFile(package) as archive:
        for member in archive.namelist():
            if not re.fullmatch(r"AF_Forecast\d*\.xlsx",member):
                continue
            for v in rows(archive,member):
                parts.setdefault(v[1][:4],[]).append(tuple(v[j] for j in [0,1,2,3,4,5,7,9]))
            print("read",member,flush=True)
    with tempfile.TemporaryDirectory() as stage:
        for year,values in parts.items():
            file = folder/"AF_Forecast"/(year+"_p000.parquet")
            df = pd.read_parquet(file)
            raw = pd.DataFrame(values,columns=fields)
            raw["Feps"] = raw.Feps.map(lambda v:float(v) if v is not None else None)
            # Missing analyst IDs are never filled. All positions must agree, including missing values.
            for c in fields:
                if c=="Fenddt":
                    continue
                if len(raw)!=len(df) or not (df[c].eq(raw[c]).fillna(False) | (df[c].isna() & raw[c].isna())).all():
                    raise ValueError(f"{year} unmatched {c}")
            df["Fenddt"]=raw.Fenddt
            df.to_parquet(Path(stage)/file.name,index=False)
        return publish(folder/"AF_Forecast",Path(stage),key)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("package",type=Path)
    print(json.dumps(recover(ap.parse_args().package)))
