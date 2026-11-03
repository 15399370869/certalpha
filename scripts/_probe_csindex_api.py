# -*- coding: utf-8 -*-
"""探测 csindex 官网历史成分/调样 API 端点(一次性侦察脚本)."""
import re
import sys

import requests

UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.csindex.com.cn/"}
BASE = "https://www.csindex.com.cn"


def main():
    r = requests.get(BASE + "/", headers=UA, timeout=30)
    html = r.text
    js = re.findall(r'src="([^"]+\.js)"', html)
    print("JS bundles:", len(js), js[:3])
    apis = set()
    for path in js[:6]:
        url = path if path.startswith("http") else BASE + (
            path if path.startswith("/") else "/" + path)
        try:
            txt = requests.get(url, headers=UA, timeout=40).text
        except Exception as e:
            print("skip", path[:60], type(e).__name__)
            continue
        for m in re.findall(r'["\'](/csindex-home/[A-Za-z0-9_\-/]+)["\']', txt):
            apis.add(m)
        for m in re.findall(r'["\']([A-Za-z0-9_\-/]*index[A-Za-z0-9_\-/]*)["\']', txt):
            if "home" in m or "cons" in m or "adjust" in m:
                apis.add(m)
    interesting = sorted(a for a in apis if any(
        k in a.lower() for k in ("cons", "adjust", "compon", "member", "weight", "item")))
    print(f"[apis] total {len(apis)}, 成分/调样相关 {len(interesting)}:")
    for a in interesting:
        print("  ", a)
    print("\n[probe] 逐个 GET/POST 试成分相关端点:")
    for a in interesting[:14]:
        u = BASE + a if a.startswith("/") else a
        for meth in ("get", "post"):
            try:
                kw = dict(headers=UA, timeout=15)
                if meth == "post":
                    kw["json"] = {"indexCode": "000852", "pageNum": 1, "pageSize": 3}
                rr = getattr(requests, meth)(u, **kw)
                body = rr.text[:150].replace("\n", " ")
                if rr.status_code == 200 and "404" not in body:
                    print(f"  {meth.upper()} {a} -> {rr.status_code} {body}")
                    break
            except Exception:
                pass


if __name__ == "__main__":
    main()
