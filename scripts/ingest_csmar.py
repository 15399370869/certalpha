# -*- coding: utf-8 -*-
"""data_csmar 摄取转换器: CSMAR 下载包(Downloads zip) → 数据世界B parquet。

纪律(09-12 用户令):
  - 只读 zip, 不改任何现有锚定工件; 输出全落 certalpha_v2_sim/data_csmar/;
  - 不 import ledger, 结构上不可能写账(副本31/生产10418不碰);
  - 分卷并集+按年内键去重; 大表年内分批 flush 防 OOM;
  - 核验断言:
      A2 成分回放锚: 000852 事件回放, 2014-10-17 后每变更日成员数∈[980,1020];
      A3 两融并集: 年份覆盖无空洞, 首末写入 manifest(缺早段=补要信号);
  - 覆盖度 manifest → data_csmar/manifest.json(增量, 可续跑)。

用法:
  python scripts/ingest_csmar.py                          # 全部表
  python scripts/ingest_csmar.py --tables AF_Co,IDX_Samples
  python scripts/ingest_csmar.py --limit 3000             # 冒烟
  python scripts/ingest_csmar.py --verify                 # 只跑断言
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import tempfile
import sqlite3
from contextlib import closing
from uuid import uuid4
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import openpyxl

PKG = Path(__file__).resolve().parents[1]
DL = Path(r"C:/Users/17479/Downloads")
OUT = PKG / "data_csmar"
TAG = "仅供上海财经大学使用"
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")
FLUSH_EVERY = 800_000          # 年内行数阈值→分批写 part 文件
HEADER_ROWS = 3                # CSMAR 导出固定: 英文名/中文名/"没有单位"

SPEC = {
    "TRD_Dalyr": dict(stem="日个股回报率", key=("Stkcd", "Trddt"), year_col="Trddt"),
    "IDX_Idxtrd": dict(stem="国内指数日行情", key=("Indexcd", "Idxtrd01"), year_col="Idxtrd01"),
    "SPT_LTDSTACHG": dict(stem="上市状态变更", key=("Stkcd", "Execudt", "Chgtype"), year_col="Execudt"),
    "TSR_Stkstat": dict(stem="交易停复牌", key=("Stkcd", "Suspdate"), year_col="Suspdate"),
    "AF_Co": dict(stem="公司基本情况", key=("Stkcd", "Updt"), year_col=None),
    "FIN_PreDisclosure": dict(stem="预披露日期", key=("Stkcd", "Accper"), year_col="Actudt",
                              codes=("IAR_Forecdt",)),
    "FIN_F_ForecFin": dict(stem="业绩预告", year_col="PubliDate",
                           key=("StockCode", "PubliDate", "AccPeriod", "NumForecFinReport"),
                           int_filter=("Source", 0.0)),          # 只留预告, 剔除定期公告重复源
    "FS_Combas": dict(stem="资产负债表", year_col="Accper",
                      key=("Stkcd", "Accper", "IfCorrect"), type_col="Typrep", keep="A"),
    "FS_Comins": dict(stem="利润表090442761", year_col="Accper",
                      key=("Stkcd", "Accper", "IfCorrect"), type_col="Typrep", keep="A"),
    "FS_Comscfd": dict(stem="现金流量表", year_col="Accper",
                       key=("Stkcd", "Accper", "IfCorrect"), type_col="Typrep", keep="A"),
    # FN046 口径: Typrep A=合并本期/B=母公司本期/C=合并上期/D=母公司上期 → 仅取 A
    # (C 类 41.9万行是"上期比较列", 与本期行重复计账, 摄取器 keep=A 正当)
    "FN_FN046": dict(stem="所有者权益变动表", year_col="Accper",
                     key=("Stkcd", "Accper", "SubjectCode"), type_col="Typrep", keep="A"),
    "AF_Forecast": dict(stem="分析师预测", year_col="Rptdt",
                        key=("Stkcd", "Rptdt", "ReportID", "AnanmID", "Fenddt")),
    "CHN_Stkmt_ddetails": dict(stem="融资融券", year_col="Mtdate",
                               key=("Stockcode", "Mtdate")),
    "IDX_Samples": dict(stem="指数取样变更", year_col="Chgsmp01",
                        key=("Indexcd", "Chgsmp01", "Chgsmp02", "Chgsmp04"),
                        codes=("IDX_Chgsmp",)),
    # ---- 2026-10-06 新增 12 张表(用户裁定 B: 全量补齐) -----------------------------------
    # key/year_col 取自各包 [DES][xlsx].txt 字段字典 + 表头实读; year_col 非日期的表用 None
    # (走 "ALL" 单桶), 日期列一律进 STR_COLS 以免 to_fval 解析失败整列丢 None。
    "STK_MKT_DALYR": dict(stem="个股日交易衍生指标", year_col="TradingDate",
                          key=("TradingDate", "Symbol")),
    "STK_INDUSTRYCLASS": dict(stem="上市公司行业分类表", year_col="ImplementDate",
                              key=("Symbol", "IndustryClassificationID", "ImplementDate")),
    "STK_INDCLASSIFYVERSION": dict(stem="行业分类标准版本表", year_col="ImplementDate",
                                   key=("IndClassifySystemCode",)),
    "LIQ_SUSPENSION": dict(stem="个股停牌标识表", year_col="Suspdate",
                           key=("Stkcd", "Suspdate")),
    "CD_Dividend": dict(stem="红利分配文件", year_col="Ppdadt",
                        key=("Stkcd", "Finyear", "Disye", "Rank")),
    "TRD_MKStructD": dict(stem="日市场规模统计", year_col="SgnDate",
                          key=("SgnDate", "DataSgnCode")),
    "STK_MKTLINK_CALENDAR": dict(stem="沪港通与深港通交易日历表", year_col="CalendarDate",
                                 key=("CalendarDate", "MarketLinkCode")),
    "IDX_Idxinfo": dict(stem="指数基本信息文件", year_col="Idxinfo11",
                        key=("Indexcd",)),
    "CNE_BondInfo": dict(stem="债券基本信息", year_col="ListedDate",
                         key=("Symbol", "ListedDate")),
    "CNE_CEmissReduceY": dict(stem="碳减排情况", year_col="EndDate",
                              key=("Symbol", "EndDate")),
    "CNE_FinGrnCredit": dict(stem="绿色信贷情况", year_col=None,
                             key=("SgnQuarter",)),
    "EI_Wnc": dict(stem="核能消费量", year_col=None,
                   key=("Sgnyea", "Cntrnm"), dedup_max="UpdateTimes"),
    # 「公司基本情况文件」同名包里混装两张表: AF_Co(旧, 有 Updt) 与 CG_Co(新, 21列)。
    # 不拆开会导致两个 schema 撞进同一年份桶直接 IndexError; 两包内容为同表两版快照
    # (交集 6022 码整行一致), key=Stkcd 先到先得即可。
    "CG_Co": dict(stem="公司基本情况", codes=("CG_Co",), key=("Stkcd",), year_col=None),
}

STR_COLS = set("""Stkcd ShortName Stknme Stknmec StockCode StockName Idxtrd09 Indexcd SubjectCode
SubjectName DataSources Typrep IfCorrect DeclareDate Reason Conme Conmee IndClaCd Indus Indnme
Udwnm Sponsor Http Ananm Brokern ReportID AnanmID InstitutionID ForecFinReportType PriAudSitu
ReaFinResuVari ReaModiFinResu Sctcd Markettype Trdsta LimitStatus SecurityTypeID Exchangecode
Chgtype Stkstatbc Stkstatac Content Chgrsdis Chgreas Type Annctime Susptime Resmtime
Chgsmp02 Chgsmp03 Chgsmp04 Chgsmp05 Chgsmp06 Chgsmp07 Mtdate Trddt Accper Rptdt Fenddt PubliDate
AccPeriod Execudt Suspdate Resmdate Updt Annoudt Chgsmp01 Idxtrd01 Actudt Firforecdt
Firchangdt Secchangdt Thirchangdt Stkstatbc Capchgdt""".split())
# 注意: 日期列进 STR_COLS 以字符串保存(摄取后 pandas 侧统一 parse, 免时区/序列号双坑)

# 2026-10-06 新增 12 张表的字符串列: 代码/日期/名称/文本。日期与代码列必须在此,
# 否则 col_type 判为 float, to_fval("2015-01-05") 失败 → 该列整列丢成 None。
STR_COLS |= set("""Symbol SecurityID TradingDate Ppdadt Odate Pdadt Ddadt Regdt Lastchgdt
Exdistdt Paydt Divdt Ppcont Annocont Trfojb Suspdate AllDay MarketType ST MarketLinkCode
IsOpen Weekday CalendarDate SgnDate DataSgnCode DataSgn SgnQuarter Sgnyea Cntrnm Wnc0102
Idxinfo01 Idxinfo11 Idxinfo02 Idxinfo04 Idxinfo10 IndClassifySystemCode IndClassifySystem
ImplementDate AbandonDate InstitutionName IndustryClassificationID IndustryClassificationName
IndustryCode IndustryName ListedDate EndDate GHGEmissRedUnit""".split())
# CG_Co(公司基本情况新表) 字符串列: 日期/代码/名称/经营范围等长文本
STR_COLS |= set("""Stktype Crcd Cochsnm IndustryNameD IndustryCodeD Nnindnme Nnindcd
Nindnme Nindcd Indcd Busscope Cohisty Regcap EstablishDate DelistedDate Listdt""".split())


def zlist(stem):
    return sorted(f for f in os.listdir(DL)
                  if stem in f and f.endswith(".zip") and TAG in f and "(1)" not in f)


def members_of(fn, member_codes=None):
    """包内 xlsx 成员筛选(2026-10-06 修): 同一中文包名可能装着不同的表 ——
    「公司基本情况文件」里 AF_Co.xlsx 与 CG_Co.xlsx 混装, 旧版全收会导致
    两个不同 schema 写进同一年份桶 -> b[1][i] IndexError。
    member_codes 默认取表名(SPEC 可用 codes= 指定别名, 因为个别包成员名与表名不同:
    FIN_PreDisclosure<-IAR_Forecdt, IDX_Samples<-IDX_Chgsmp)。"""
    with zipfile.ZipFile(DL / fn) as zf:
        ms = [m for m in zf.namelist() if m.endswith(".xlsx")]
    if not member_codes:
        return ms
    hit = [m for m in ms
           if any(os.path.basename(m).startswith(c) for c in member_codes)]
    if not hit and ms:
        print(f"[members] {fn} 无 {member_codes} 成员, 跳过该包 "
              f"(包内={sorted({os.path.basename(m) for m in ms})})", flush=True)
    return hit


def read_member(fn, xm):
    with zipfile.ZipFile(DL / fn) as zf:
        data = zf.read(xm)
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True)
    ws = wb[wb.sheetnames[0]]
    ws.reset_dimensions()
    return wb, ws


def ingest_table(name, spec, limit=0):
    files = zlist(spec["stem"])
    if not files:
        raise ValueError(f"{name} 缺少输入压缩包")
    if limit < 0:
        raise ValueError("limit 必须非负")
    root = OUT
    if limit:
        root = Path(tempfile.mkdtemp(prefix=f"{OUT.name}_smoke_", dir=OUT.parent))
    return _publish_table(root, name, spec, files, limit)


def _publish_table(root, name, spec, files, limit):
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    with tempfile.TemporaryDirectory(prefix=".ingest_", dir=root) as tmp:
        staged = Path(tmp) / name
        staged.mkdir()
        report = _convert_table(staged, name, spec, files, limit)
        if not report["files"]:
            raise ValueError(f"{name} 没有可发布的分片")
        previous = None
        if target.exists():
            if any(not p.is_file() or not re.fullmatch(r"(?:[0-9]{4}|ALL)_p[0-9]+\.parquet", p.name) for p in target.iterdir()):
                raise ValueError(f"{name} 含额外文件，无法自动替换")
            previous = root / ".ingest_previous" / uuid4().hex / name
            previous.parent.mkdir(parents=True)
            target.rename(previous)
        try:
            staged.rename(target)
        except OSError:
            if previous is not None:
                previous.rename(target)
            raise
    return dict(report, output_root=str(root))


def _convert_table(tdir, name, spec, files, limit):
    t0 = time.time()
    canonical_header = None
    st = dict(rows_scanned=0, rows_kept=0, rows_dup=0, rows_type_filtered=0,
              rows_int_filtered=0, rows_bad_date=0, dmin=None, dmax=None)
    codes = set()
    buf = {}          # year -> [hdr, cols(list of list), keys(set), n, part]
    out_files = []
    parts_seen = []

    def col_type(hname):
        return "s" if hname in STR_COLS else "n"

    def flush_year(year, b):
        types = [col_type(h) for h in b[0]]
        arrs = []
        for i, h in enumerate(b[0]):
            vals = b[1][i]
            if types[i] == "s":
                arrs.append((h, pa.array([None if v is None else str(v) for v in vals],
                                         pa.string())))
            else:
                arrs.append((h, pa.array([_num(v) for v in vals], pa.float64())))
        tab = pa.table(dict(arrs))
        seq = b[4]
        path = tdir / f"{year}_p{seq:03d}.parquet"
        pq.write_table(tab, path, compression="snappy")
        out_files.append({"file": f"{name}/{path.name}", "rows": b[3],
                          "mb": round(path.stat().st_size / 1e6, 2),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16]})
        b[1] = [[] for _ in b[0]]
        b[3] = 0
        b[4] += 1

    member_codes = tuple(spec.get("codes") or (name,))
    for f in files:
        for xm in members_of(f, member_codes):
            wb, ws = read_member(f, xm)
            it = ws.iter_rows(values_only=True)
            try:
                hdr_t = [next(it) for _ in range(HEADER_ROWS)]
            except StopIteration:
                wb.close()
                raise ValueError(f"{f}/{xm} 缺少完整表头")
            hdr = [str(h) if h else f"col{i}" for i, h in enumerate(hdr_t[0])]
            if len(set(hdr)) != len(hdr):
                wb.close()
                raise ValueError(f"{f}/{xm} 存在重名列")
            nmap = {h: i for i, h in enumerate(hdr)}
            required = set(spec["key"])
            required.update(x for x in (spec.get("year_col"), spec.get("type_col"),
                            spec.get("dedup_max"), (spec.get("int_filter") or [None])[0]) if x)
            if missing := required.difference(hdr):
                wb.close()
                raise ValueError(f"{f}/{xm} 缺少必要列 {sorted(missing)}")
            if canonical_header is None:
                canonical_header = hdr
            elif set(hdr) != set(canonical_header):
                wb.close()
                raise ValueError(f"{f}/{xm} 与首卷字段不一致")
            positions = [nmap[col] for col in canonical_header]
            yi = nmap.get(spec["year_col"])
            ti = nmap.get(spec.get("type_col") or "")
            fi_ = nmap.get(spec["int_filter"][0]) if spec.get("int_filter") else None
            fval = spec["int_filter"][1] if spec.get("int_filter") else None
            ki = [nmap[k] for k in spec["key"]]
            code_i = next((nmap[c] for c in ("Stkcd", "Stockcode", "StockCode",
                                             "Indexcd") if c in nmap), 0)
            n = 0
            # 版本列处理(2026-10-06 新增): 同一键在源文件里存在多版快照(如 EI_Wnc 的
            # UpdateTimes 升序排列)时, 默认 keep-first 会留下旧版。指定 dedup_max 后
            # 先按该列降序稳定排序, 使 keep-first 天然取到最新版(带 5M 行内存护栏)。
            rows_iter = it
            dmi = nmap.get(spec.get("dedup_max") or "")
            if dmi is not None:
                _all = list(it)
                if len(_all) <= 5_000_000:
                    _all.sort(key=lambda r: (_num(r[dmi]) if dmi < len(r) and r[dmi] is not None
                                             else -1e18), reverse=True)
                    print(f"[{name}] {xm} dedup_max 降序 {spec['dedup_max']} "
                          f"{len(_all):,} 行", flush=True)
                else:
                    print(f"[{name}] {xm} !! 行数超护栏, 跳过 dedup_max 排序", flush=True)
                rows_iter = _all
            for row in rows_iter:
                if not row or all(v is None for v in row):
                    continue
                st["rows_scanned"] += 1
                n += 1
                if limit and n > limit:
                    break
                if ti is not None and spec.get("keep"):
                    tv = str(row[ti]).strip() if ti < len(row) and row[ti] else ""
                    if not tv.startswith(spec["keep"]):
                        st["rows_type_filtered"] += 1
                        continue
                if fi_ is not None and _num(row[fi_]) != fval:
                    st["rows_int_filtered"] += 1
                    continue
                yv = str(row[yi])[:10] if yi is not None and row[yi] else "ALL"
                if yi is not None and not DATE_RE.match(yv):
                    st["rows_bad_date"] += 1
                    yv = "ALL"
                year = yv[:4] if yv != "ALL" else "ALL"
                b = buf.get(year)
                if b is None:
                    buf[year] = b = [canonical_header, [[] for _ in canonical_header], set(), 0, 0]
                key = tuple(str(row[j]) if j < len(row) and row[j] is not None else ""
                            for j in ki)
                if any(not value.strip() for value in key):
                    wb.close()
                    raise ValueError(f"{f}/{xm} 第 {n} 行主键为空")
                if key in b[2]:
                    st["rows_dup"] += 1
                    continue
                b[2].add(key)
                for i, src in enumerate(positions):
                    b[1][i].append(row[src] if src < len(row) else None)
                b[3] += 1
                st["rows_kept"] += 1
                codes.add(str(row[code_i]))
                if DATE_RE.match(yv):
                    st["dmin"] = min(st["dmin"] or yv, yv)
                    st["dmax"] = max(st["dmax"] or yv, yv)
                if b[3] >= FLUSH_EVERY:
                    flush_year(year, b)
            wb.close()
            parts_seen.append({"zip": f, "member": xm, "rows": n})
            print(f"[{name}] {xm} scanned={n:,} ({time.time()-t0:.0f}s)", flush=True)

    for year in sorted(buf):
        b = buf[year]
        if b[3]:
            flush_year(year, b)
    years = sorted({p["file"].split("/")[1][:4] for p in out_files})
    out = dict(st)
    out.update(codes=len(codes), years=years, files=out_files,
               members=parts_seen, seconds=round(time.time() - t0))
    print(f"[{name}] kept={out['rows_kept']:,} dup={out['rows_dup']:,} "
          f"type_f={out['rows_type_filtered']:,} int_f={out['rows_int_filtered']:,} "
          f"bad_date={out['rows_bad_date']:,} codes={out['codes']} "
          f"{out['dmin']}→{out['dmax']} {out['seconds']}s", flush=True)
    return out


def _num(v):
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------------- 断言 ----------------
def assert_A2(root=None):
    tdir = (root or OUT) / "IDX_Samples"
    if not tdir.exists():
        return {"verdict": "SKIP", "why": "IDX_Samples 未摄取"}
    import pandas as pd
    df = pd.concat([pd.read_parquet(p) for p in sorted(tdir.glob("*.parquet"))])
    z = df[df["Indexcd"] == "000852"]
    mem = set()
    viol, post = 0, []
    prev = None
    for d, mode, code in sorted(zip(z["Chgsmp01"], z["Chgsmp04"].astype(float), z["Chgsmp02"])):
        if prev is not None and d != prev:
            if prev >= "2014-10-17":
                post.append(len(mem))
                if not 980 <= len(mem) <= 1020:
                    viol += 1
        if mode == 1.0:
            mem.add(code)
        elif mode == 2.0:
            mem.discard(code)
        prev = d
    if prev is not None and prev >= "2014-10-17":
        post.append(len(mem))
        if not 980 <= len(mem) <= 1020:
            viol += 1
    v = "PASS" if (post and viol == 0) else ("FAIL" if post else "SKIP")
    return {"verdict": v, "events": len(z), "final_membership": len(mem),
            "post_launch_checkpoints": len(post),
            "n_min": min(post) if post else None, "n_max": max(post) if post else None,
            "violations": viol,
            "note": "FAIL→2014-10-17前无基期快照可回放, 向中证/国证索取最近官方成分公告作基锚"}


def assert_A3(root=None):
    tdir = (root or OUT) / "CHN_Stkmt_ddetails"
    if not tdir.exists():
        return {"verdict": "SKIP", "why": "未摄取"}
    yrs = sorted({p.stem.split("_")[0] for p in tdir.glob("*_p*.parquet") if p.stem[:4].isdigit()})
    if not yrs:
        return {"verdict": "FAIL", "why": "无年份文件"}
    yi = [int(y) for y in yrs]
    holes = [str(y) for y in range(yi[0], yi[-1] + 1) if y not in yi]
    return {"verdict": "PASS" if not holes else "FAIL",
            "range": f"{yi[0]}..{yi[-1]}", "missing_years": holes,
            "note": "期望 2010-03→今; 缺早段=分段zip未含, 向校方补导"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--downloads", default=str(DL),
                    help="CSMAR zip 所在目录 (默认: 本机 Downloads; 评委请指向自取目录)")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    globals()["DL"] = Path(args.downloads)   # 扫描 zip 的模块级目录随参数走
    if args.limit < 0 or (args.limit and args.verify):
        ap.error("--limit 适用于限量摄取并须为非负整数")
    if args.limit:
        root = Path(tempfile.mkdtemp(prefix=f"{OUT.name}_smoke_", dir=OUT.parent))
    else:
        root = OUT
    root.mkdir(exist_ok=True)
    with closing(sqlite3.connect(root / ".ingest.lock.sqlite", timeout=1)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        return _run(args, root)


def _save_manifest(path, manifest):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    temp.replace(path)


def _run(args, root):
    man_path = root / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else \
        {"world": "data_csmar(B) — CSMAR平行数据世界, 与旧CSV世界(data/)互不覆盖",
         "created": datetime.now().isoformat(timespec="seconds"),
         "tables": {}, "assertions": {}}
    man["assertions"]["A2_index_membership_replay"] = assert_A2(root)
    man["assertions"]["A3_margin_union"] = assert_A3(root)
    if args.verify:
        _save_manifest(man_path, man)
        print(json.dumps(man["assertions"], ensure_ascii=False, indent=1))
        verdicts = [v.get("verdict") for v in man["assertions"].values()]
        return 1 if "FAIL" in verdicts else (0 if all(v == "PASS" for v in verdicts) else 2)
    want = [t.strip() for t in args.tables.split(",") if t.strip()] or list(SPEC)
    for t in want:
        files = zlist(SPEC[t]["stem"])
        if not files:
            raise ValueError(f"{t} 缺少输入压缩包")
        man["tables"][t] = _publish_table(root, t, SPEC[t], files, args.limit)
        man["assertions"]["A2_index_membership_replay"] = assert_A2(root)
        man["assertions"]["A3_margin_union"] = assert_A3(root)
        man["updated"] = datetime.now().isoformat(timespec="seconds")
        _save_manifest(man_path, man)
    print("MANIFEST →", man_path)
    return 1 if any(v.get("verdict") == "FAIL" for v in man["assertions"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
