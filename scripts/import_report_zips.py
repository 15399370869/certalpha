import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""一次性导入: 微信研报 zip → PDF 原件入 rag_pdfs/ + 论文卡片入 RAG。

round19 CTA 合集(3 zip) + round20 金工合集(4 zip), 按 MD5 去重。
"""
import hashlib
import os
import shutil
import sys
import zipfile

sys.path.insert(0, _ca_repo(''))
from certalpha.paper_miner import (DocMeta, ingest_paper_card, pdf_dir,
                                   _safe_pdf_name, DEFAULT_NOTES_DIR)

SRC_DIR = _ca_path('CERTALPHA_USER_ROOT', r"\xwechat_files\wxid_tanpz5146zvi22_863a\msg\file\2026-08")
ZIPS_CTA = ["ResearchReportList-f0d4c804.zip", "ResearchReportList-972cf4b0.zip",
            "ResearchReportList-.zip"]
ZIPS_FE = ["ResearchReportList-85.zip", "ResearchReportList-232d9bf5.zip",
           "ResearchReportList-89a606f1.zip", "ResearchReportList-81e95157.zip"]
TMP = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Temp", "report_import")


def fix_name(raw: str) -> str:
    """zipfile 对 GBK 文件名的乱码修复。"""
    try:
        return raw.encode("cp437").decode("gbk")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return raw


def extract_pdfs(zips: list[str], out_dir: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for zi, zname in enumerate(zips):
        zp = os.path.join(SRC_DIR, zname)
        if not os.path.isfile(zp):
            print(f"缺 zip: {zname}")
            continue
        with zipfile.ZipFile(zp) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                name = fix_name(info.filename)
                if not name.lower().endswith(".pdf"):
                    continue
                dest = os.path.join(out_dir, f"z{zi}_{os.path.basename(name)}")
                with z.open(info) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                paths.append(dest)
    return paths


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def import_batch(pdf_paths: list[str], batch_label: str) -> tuple[int, int]:
    """去重 → 复制原件到 rag_pdfs/ → 写论文卡片。返回(导入数, 跳过数)。"""
    seen: dict[str, str] = {}
    ok_n = skip_n = 0
    for p in pdf_paths:
        try:
            digest = md5(p)
        except OSError:
            skip_n += 1
            continue
        if digest in seen:
            skip_n += 1
            continue
        seen[digest] = p
    for digest, p in seen.items():
        base = os.path.splitext(os.path.basename(p))[0]
        # 去掉 z{i}_ 前缀还原原始名
        orig = base.split("_", 1)[1] if "_" in base else base
        title = orig[:80]
        fname = _safe_pdf_name(f"{batch_label}_{title}")
        dest = os.path.join(pdf_dir(DEFAULT_NOTES_DIR), fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            skip_n += 1
            continue
        try:
            os.makedirs(pdf_dir(DEFAULT_NOTES_DIR), exist_ok=True)
            shutil.copy2(p, dest)
        except OSError as e:
            print(f"复制失败 {title[:30]}: {e}")
            skip_n += 1
            continue
        doc = DocMeta(title=title, source="local_pdf", source_url=p,
                      published="", abstract=f"(券商研报原件, {batch_label})",
                      pdf_name=fname)
        ingest_paper_card(doc, notes_dir=DEFAULT_NOTES_DIR)
        ok_n += 1
    return ok_n, skip_n


def main():
    print("== 解压 CTA 合集 ==")
    cta_dir = os.path.join(TMP, "cta")
    cta = extract_pdfs(ZIPS_CTA, cta_dir)
    print(f"CTA PDF: {len(cta)}")
    print("== 解压金工合集 ==")
    fe_dir = os.path.join(TMP, "fe")
    fe = extract_pdfs(ZIPS_FE, fe_dir)
    print(f"金工 PDF: {len(fe)}")
    print("== 导入 CTA(带 MD5 去重) ==")
    n1, s1 = import_batch(cta, "CTA")
    print(f"CTA 导入 {n1}, 跳过 {s1}")
    print("== 导入金工(跨批去重: 与 CTA 已导入的 MD5 不冲突即可) ==")
    n2, s2 = import_batch(fe, "金工")
    print(f"金工导入 {n2}, 跳过 {s2}")
    print(f"\n完成: 共导入 {n1 + n2} 份 PDF 原件 + 论文卡片")


if __name__ == "__main__":
    main()
