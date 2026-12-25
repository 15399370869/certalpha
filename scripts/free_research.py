"""Opt-in, credential-free public source refresh for the local research centre."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from certalpha.free_catalog import STORE, SOURCES, DOIS, save, update, market_comparison
from certalpha.free_sources import fetch, search, verify_paper, capture, original


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="cmd",required=True)
    commands.add_parser("catalog")
    commands.add_parser("markets")
    p=commands.add_parser("papers")
    p.add_argument("query")
    p.add_argument("--check-first-pdf",action="store_true")
    p=commands.add_parser("verify")
    p.add_argument("doi",nargs="*")
    p=commands.add_parser("disclosures")
    p.add_argument("kind",choices=["relation","fulltext"])
    p.add_argument("start")
    p.add_argument("end")
    p.add_argument("--stock",default="")
    p.add_argument("--page",type=int,default=1)
    args=parser.parse_args()
    if args.cmd=="catalog":
        print(update({k:fetch(u) for k,u in SOURCES.items()}))
    elif args.cmd=="markets":
        print(market_comparison({k:fetch(f"https://data.jkpfactors.com/public/[{k}]_[all_factors]_[monthly]_[vw_cap].parquet")
                                 for k in ("chn","usa")}))
    elif args.cmd=="verify":
        for key in args.doi or DOIS.values():
            r=verify_paper(key)
            print(key,r["title_match"],r["alerts"],r["states"])
            if not r["title_match"] and not r["alerts"]:
                continue
            slug=next((s for s,d in DOIS.items() if d==r["doi"]),sha256(r["doi"].encode()).hexdigest())
            save(STORE/"papers"/(slug+".json"),r)
    elif args.cmd=="papers":
        r=search(args.query)
        print(r["states"])
        if not r["rows"]:
            raise SystemExit("No results. Existing files preserved.")
        if args.check_first_pdf:
            article=next((x for x in r["rows"] if x.get("version")),None)
            if article:
                article["original"]=original(article["version"],article["name"])
        save(STORE/"topics"/(sha256(args.query.encode()).hexdigest()+".json"),r)
    else:
        r=capture(args.kind,args.start,args.end,args.stock,args.page)
        print("matched",len(r["rows"]),"upstream total",r["total"])


if __name__=="__main__":
    main()
