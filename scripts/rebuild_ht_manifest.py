import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
r"""优化意见#2: ht_manifest.json 四路对齐重建 (manifest ↔ pdf ↔ text ↔ db)。

旧 manifest 63条 file 全为 null——溯源断链。卡片头部的
`**PDF**: \`htNN_*.pdf\`` 与 `**证据等级**: A(...)` 是现成 join key。
输出: ht_manifest.json(重建, 原文件备份 .bak) + manifests/kb_count.json。
"""
import json, os, re, sqlite3, shutil, datetime

D = _ca_path('CERTALPHA_WS_ROOT', r"\data")
old_path = os.path.join(D, "ht_manifest.json")
shutil.copy2(old_path, old_path + ".bak")
old = {r["no"]: r for r in json.load(open(old_path, encoding="utf-8"))}

con = sqlite3.connect(os.path.join(D, "ht_ai_series.db"))
db = {r[0]: r for r in con.execute(
    "SELECT no, evidence, pdf_file, pages FROM articles")}

ev_re = re.compile(r"\*\*证据等级\*\*[:：]\s*([ABCD][⁺⁻±+\-]?(?:\([^)\n]{0,14}\))?)")
pdf_re = re.compile(r"\*\*PDF\*\*[:：]\s*`([^`]+\.pdf)`")

records = []
for no in sorted(old):
    o = old[no]
    card_rel = f"ht_kb/ht{no:02d}.md"
    card = os.path.join(D, card_rel)
    ev, pdf_name, page_img = "", "", 0
    if os.path.exists(card):
        t = open(card, encoding="utf-8", errors="replace").read()
        m = ev_re.search(t)
        ev = m.group(1) if m else ""
        m = pdf_re.search(t)
        pdf_name = m.group(1) if m else ""
    pdf_dir = os.path.join(D, "ht_pdfs")
    pdf_exists = bool(pdf_name) and os.path.exists(os.path.join(pdf_dir, pdf_name))
    # 实际扫描 pdf 目录兜底(htNN_*.pdf)
    if not pdf_exists:
        for f in os.listdir(pdf_dir):
            if re.match(rf"ht{no:02d}_", f):
                pdf_name, pdf_exists = f, True
                break
    text_rel = ""
    for cand in (f"ht_texts/ht{no:02d}.txt", f"ht_texts/ht{no:02d}.md"):
        if os.path.exists(os.path.join(D, cand)):
            text_rel = cand
            break
    pages_dir = os.path.join(D, "ht_pages", f"ht{no:02d}")
    if os.path.isdir(pages_dir):
        page_img = len([f for f in os.listdir(pages_dir) if f.endswith(".jpg")])
    db_ev, _db_pdf, _db_pages = db.get(no, ("", "", 0, 0))[0:3]
    records.append({
        "no": no,
        "title": o.get("title", ""),
        "url": o.get("url", ""),
        "file": pdf_name if pdf_exists else None,
        "pdf_exists": pdf_exists,
        "text_file": text_rel or None,
        "card": card_rel if os.path.exists(card) else None,
        "page_images": page_img,
        "figures_in_db": 0,   # 二次填充
        "evidence": ev or db_ev,
        "db_row": no in db,
    })

fig = con.execute("SELECT article_no, COUNT(*) FROM figures GROUP BY article_no")
figmap = dict(fig)
for r in records:
    r["figures_in_db"] = figmap.get(r["no"], 0)
con.close()

json.dump(records, open(old_path, "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

# ---- 交叉计数 manifest (#3 一部分) ----
n = len(records)
summary = {
    "updated": datetime.datetime.now().isoformat(timespec="seconds"),
    "articles": n,
    "articles_db": sum(1 for r in records if r["db_row"]),
    "evidence_A": sum(1 for r in records if r["evidence"].startswith("A")),
    "evidence_B": sum(1 for r in records if r["evidence"].startswith("B")),
    "evidence_unknown": sum(1 for r in records if not r["evidence"]),
    "with_pdf": sum(1 for r in records if r["pdf_exists"]),
    "with_text": sum(1 for r in records if r["text_file"]),
    "with_card": sum(1 for r in records if r["card"]),
    "page_images": sum(r["page_images"] for r in records),
    "figures": sum(r["figures_in_db"] for r in records),
    "gf_kb_cards": len([f for f in os.listdir(os.path.join(D, "gf_kb"))
                        if f.endswith(".md")]),
    "gf_repro_scripts": len([f for f in os.listdir(os.path.join(D, "repro_gf_dl"))
                             if f.endswith(".py")]),
}
os.makedirs(os.path.join(D, "manifests"), exist_ok=True)
json.dump(summary, open(os.path.join(D, "manifests", "kb_count.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
