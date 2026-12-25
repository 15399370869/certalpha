"""Opt-in public metadata fetches. Never send expressions, chat history or credentials."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone, timedelta
from hashlib import sha256
import json
import re
from urllib.parse import quote
from xml.etree import ElementTree
import requests
from .free_catalog import STORE, stamp, save, load, DOIS, SOURCES, update

ARXIV="https://export.arxiv.org/api/query"
OA="https://api.openalex.org/works"
S2="https://api.semanticscholar.org/graph/v1/paper/search"
CN="https://www.cninfo.com.cn/new/hisAnnouncement/query"
CR="https://api.crossref.org/works/"
HEAD={"User-Agent":"CertAlpha local public research/1.0"}


def fetch(url, params=None, *, post=False, limit=4_000_000):
    headers=dict(HEAD)
    if url==CN:
        headers["Referer"]="https://www.cninfo.com.cn/"
    with requests.Session() as session:
        # Do not pick up .netrc or local provider credentials.
        session.trust_env=False
        with session.request("POST" if post else "GET",url,params=None if post else params,
                             data=params if post else None,headers=headers,stream=True,
                             allow_redirects=False,timeout=(4,12)) as response:
            if response.status_code!=200:
                raise ValueError("HTTP "+str(response.status_code))
            data=bytearray()
            for part in response.iter_content(65536):
                data.extend(part)
                if len(data)>limit:
                    raise ValueError("response size limit")
            return bytes(data)


def doi(text):
    value=str(text or "").strip().lower()
    value=re.sub(r"^https?://(dx\.)?doi.org/","",value)
    return value if re.fullmatch(r"10\.\d{4,9}/[-._;()/:a-z0-9]+",value) else ""


def title_key(value):
    return re.sub(r"[\W_]+","",value.casefold())


def search_one(source,q):
    if source=="arXiv":
        raw=fetch(ARXIV,{"search_query":'all:"'+q.replace('"','')+'"',"max_results":6})
        for p in ElementTree.fromstring(raw).findall("{*}entry"):
            code=p.findtext("{*}id","").split("/abs/")[-1]
            if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?v\d+",code):
                continue
            yield (p.findtext("{*}title",""),p.findtext("{*}doi"),"https://arxiv.org/abs/"+code,
                   p.findtext("{*}published","")[:10],code)
    elif source=="OpenAlex":
        obj=json.loads(fetch(OA,{"search":q,"per_page":8}))
        for p in obj["results"]:
            yield p["title"],p.get("doi"),p["id"],p.get("publication_date"),None
    else:
        params={"query":q,"fields":"title,externalIds,year,url"}
        try:
            obj=json.loads(fetch(S2,{**params,"limit":8}))
        except ValueError as e:
            if str(e)!="HTTP 429":
                raise
            obj=json.loads(fetch(S2+"/bulk",params))
        for p in obj["data"][:8]:
            yield p["title"],(p.get("externalIds") or {}).get("DOI"),p["url"],p.get("year"),None


def merge(items):
    records=[]
    for source,entries in items.items():
        for title,d,url,day,version in entries:
            if not title or not url or not url.startswith("https://"):
                continue
            d=doi(d)
            title=" ".join(title.split())
            # Never collapse two distinct DOIs or two arXiv versions on title alone.
            found=next((r for r in records if ((d and r["doi"]==d) or
                        (not (d and r["doi"]) and title_key(title)==title_key(r["name"])))
                        and not (version and r.get("version") and version!=r["version"])),None)
            if not found:
                found=dict(name=title,doi=d,url=url,date=str(day or ""),origins=[],version=version)
                records.append(found)
            if d and not found["doi"]:
                found["doi"]=d
            if version:
                found["version"]=version
            found["origins"].append({"source":source,"url":url,"date":str(day or "")})
    return records


def search(q):
    q=q.strip()
    if not 2<=len(q)<=120 or not all(c.isprintable() for c in q):
        raise ValueError("请输入 2 至 120 个字符的公开检索词")
    data,states={},{}
    with ThreadPoolExecutor(3) as pool:
        jobs={s:pool.submit(lambda k:list(search_one(k,q)),s) for s in ("arXiv","OpenAlex","Semantic Scholar")}
        for source,job in jobs.items():
            try:
                data[source]=job.result()
                states[source]=str(len(data[source]))+" 条"
            except (ValueError,TypeError,KeyError,AttributeError,requests.RequestException,ElementTree.ParseError) as e:
                states[source]=str(e) if str(e).startswith("HTTP ") else "未取得结果"
    return dict(rows=merge(data),states=states,collected=stamp())


def verify_paper(value):
    key=doi(value)
    if not key:
        raise ValueError("无效 DOI")
    url="https://doi.org/"+key
    row=dict(doi=key,url=url,collected=stamp(),name=key,states={},references=[],alerts=[],
             oa="",title_match=False)
    endpoints={"Crossref":CR+quote(key,safe="/"),"OpenAlex":OA+"/"+url}
    names={}
    with ThreadPoolExecutor(2) as pool:
        for source,f in {s:pool.submit(fetch,u) for s,u in endpoints.items()}.items():
            try:
                b=f.result()
                info=json.loads(b)
                if source=="Crossref":
                    m=info["message"]
                    if doi(m["DOI"])!=key:
                        raise ValueError("DOI mismatch")
                    names[source]=m["title"][0]
                    row["date"]="-".join(map(str,m.get("published",{}).get("date-parts",[[]])[0]))
                    row["references"]=[doi(x.get("DOI")) for x in m.get("reference",[]) if doi(x.get("DOI"))]
                    for k in ("update-to","updated-by"):
                        for item in m.get(k) or []:
                            row["alerts"].append(k+" "+str(item.get("type","更正待查")))
                else:
                    if doi(info["doi"])!=key:
                        raise ValueError("DOI mismatch")
                    names[source]=info["title"]
                    if info.get("is_retracted"):
                        row["alerts"].append("OpenAlex 已标记撤稿")
                    row["cited_by"]=info.get("cited_by_count")
                    row["works"]=[u for u in info.get("referenced_works",[]) if re.fullmatch(r"https://openalex.org/W\d+",u)]
                    loc=info.get("best_oa_location") or {}
                    row["oa"]=loc.get("pdf_url") or loc.get("landing_page_url") or ""
                row["states"][source]=sha256(b).hexdigest()
            except (ValueError,TypeError,KeyError,IndexError,requests.RequestException):
                row["states"][source]="未核验"
    row["title_match"]=len(names)==2 and len({title_key(t) for t in names.values() if t})==1 and all(names.values())
    row["name"]=names.get("Crossref") or names.get("OpenAlex") or key
    if len(names)==2 and not row["title_match"]:
        row["alerts"].append("跨库题名不一致")
    return row


def original(version,title):
    # Only immutable arXiv versions from a fixed host. Never dereference arbitrary metadata URLs.
    if not re.fullmatch(r"\d{4}\.\d{4,5}v\d+",version):
        raise ValueError("需要带版本的 arXiv 编号")
    import pymupdf as fitz
    url="https://arxiv.org/pdf/"+version
    b=fetch(url,limit=20_000_000)
    if not b.startswith(b"%PDF-"):
        raise ValueError("not PDF")
    with fitz.open(stream=b,filetype="pdf") as doc:
        if not 0<len(doc)<=500 or not title_key(title) or title_key(title) not in title_key(doc[0].get_text()):
            raise ValueError("首页题名不匹配")
        pages=[sha256(page.get_text().encode()).hexdigest() for page in doc]
    return dict(url=url,version=version,sha256=sha256(b).hexdigest(),pages=pages,checked=stamp())


def disclosures(kind, start, end, stock="", page=1):
    if kind not in ("relation","fulltext") or not (1<=page<=100):
        raise ValueError("invalid disclosure query")
    a,b=date.fromisoformat(start),date.fromisoformat(end)
    if not 0<=(b-a).days<=366 or (stock and not re.fullmatch(r"\d{6},[a-zA-Z0-9]+",stock)):
        raise ValueError("invalid period or security")
    raw=fetch(CN,dict(pageNum=page,pageSize=30,column="sse" if stock.startswith("6") else "szse",
                 tabName=kind,stock=stock,searchkey="",seDate=start+"~"+end),post=True)
    doc=json.loads(raw)
    rows={}
    for r in doc["announcements"] or []:
        code=r.get("secCode") or ""
        file=r.get("adjunctUrl") or ""
        key=str(r.get("announcementId",""))
        if not re.fullmatch(r"\d{6}",code) or (stock and code!=stock[:6]) or not key.isdigit():
            continue
        if not re.fullmatch(r"finalpage/\d{4}-\d{2}-\d{2}/"+key+r"\.pdf",file,re.I):
            continue
        if not r.get("announcementTime"):
            continue
        dt=datetime.fromtimestamp(r["announcementTime"]/1000,tz=timezone(timedelta(hours=8)))
        if not a<=dt.date()<=b:
            continue
        rows[code+":"+key]=dict(id=code+":"+key,code=code,name=re.sub("<[^>]+>","",r["announcementTitle"]),
            date=dt.isoformat(),precision="date" if not any([dt.hour,dt.minute,dt.second]) else "timestamp",
            url="https://static.cninfo.com.cn/"+file,kind=kind)
    return dict(collected=stamp(),rows=list(rows.values()),total=doc.get("totalAnnouncement"),
                start=start,end=end,page=page,stock=stock,kind=kind,sha256=sha256(raw).hexdigest())


def capture(kind, start, end, stock="", page=1):
    data=disclosures(kind,start,end,stock,page)
    if data["rows"]:
        save(STORE/"disclosures"/(data["sha256"]+".json"),data)
    return data
