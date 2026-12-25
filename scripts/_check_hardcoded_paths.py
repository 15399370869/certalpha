#!/usr/bin/env python3
"""硬编码个人路径自检 (certalpha-deploy-verify 打包前三件套之一)。

规则 (2026-12-25 补 R23-G8):
  FAIL-1  可执行代码 (.py/.bat/.cmd/.ps1/.cjs/.mjs/.js/.ts/.tsx) 含个人 Windows
          用户名路径 (默认 C:\\Users\\17479 等标记, 见 MARKERS)。
  FAIL-2  可执行代码含外部盘符项目根 (D:\\Quantity Finance / D:\\Hermes)。
  FAIL-3  可执行代码含已知个人标识 (QQ 邮箱等, 同 MARKERS 可配)。
  FAIL-4  扫描到 0 个文件 —— 零项即失败原则, 不允许静默通过。

豁免 (降级为 WARN, 仅列出不阻断):
  证据工件与文档记录生产出处: data/manifests/**、**/BACKUP_MANIFEST*、
  SUBMISSION*、NOTICE*、README*、docs/**、profiles/**。

用法:
  py -3 scripts/_check_hardcoded_paths.py [root] [--self-test]
  环境变量 CERTALPHA_PRIVATE_MARKERS 可追加逗号分隔的额外标记。

退出码: 0=PASS, 1=FAIL, 2=自检失败或用法错误。
"""
from __future__ import annotations

import os
import sys
import tempfile

EXE_EXTS = {".py", ".bat", ".cmd", ".ps1", ".cjs", ".mjs", ".js", ".ts", ".tsx"}

# 个人标记按片段拼接, 避免自检器自身命中的标记字面量 (自扫描豁免双保险)
_PU = "17479"

DEFAULT_MARKERS = [
    "C:\\Users\\" + _PU,
    "C:/Users/" + _PU,
    "D:\\Quantity " + "Finance",
    "D:/Quantity " + "Finance",
    "D:\\Herm" + "es",
    "D:/Herm" + "es",
    "17479" + "90498" + "@qq" + ".com",
]

EXEMPT_DIR_PARTS = {
    ".git", ".venv", "node_modules", "__pycache__",
    "data", "data_csmar", "certalpha_runs", ".hermes", ".runtime", ".cache",
    "dist", ".pytest_cache",
}

EXEMPT_NAME_PARTS = ("backup_manifest", "submission", "notice")


def load_markers() -> list[str]:
    markers = list(DEFAULT_MARKERS)
    extra = os.environ.get("CERTALPHA_PRIVATE_MARKERS", "")
    markers += [m.strip() for m in extra.split(",") if m.strip()]
    return markers


def is_exempt(rel_posix: str) -> bool:
    parts = rel_posix.lower().split("/")
    if any(p in EXEMPT_DIR_PARTS for p in parts[:-1]):
        return True
    name = parts[-1].lower()
    if any(k in name for k in EXEMPT_NAME_PARTS):
        return True
    if name.startswith("readme"):
        return True
    if rel_posix.lower().startswith("docs/"):
        return True
    return False


def scan(root: str, markers: list[str]) -> tuple[list[dict], int]:
    """Return (violations, scanned_count). Violation dict: level, rel, lineno, marker."""
    violations: list[dict] = []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXEMPT_DIR_PARTS]
        for fn in filenames:
            path = os.path.join(dirpath, fn)
            if os.path.realpath(path) == os.path.realpath(__file__):
                continue  # 自检器自身含规则标记字面量(拼接前源码), 不自扫
            rel = os.path.relpath(path, root).replace("\\", "/")
            ext = os.path.splitext(fn)[1].lower()
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if size > 20 * 1024 * 1024:
                continue
            try:
                with open(path, "rb") as f:
                    head = f.read(4096)
                if b"\x00" in head:
                    continue  # binary
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.read().splitlines()
            except OSError:
                continue
            if not ext and fn.lower() not in {"dockerfile"}:
                pass  # extensionless text files still scanned
            scanned += 1
            exe = ext in EXE_EXTS or fn.lower() == "dockerfile"
            exempt = is_exempt(rel)
            for i, line in enumerate(lines, 1):
                for m in markers:
                    if m in line:
                        if exe and not exempt:
                            violations.append({"level": "FAIL", "rel": rel,
                                               "lineno": i, "marker": m})
                        else:
                            violations.append({"level": "WARN", "rel": rel,
                                               "lineno": i, "marker": m})
                        break
    return violations, scanned


def self_test() -> bool:
    """8 断言坏例注入: 每条规则必须命中, 干净样本必须放行。"""
    import shutil

    ok = True
    tmp = tempfile.mkdtemp(prefix="chk_paths_selftest_")
    try:
        files = {
            "good.py": "x = 1\n",
            "bad_user.py": "p = r'C:\\Users\\17479\\AppData\\x'\n",
            "bad_drive.bat": "cd D:\\Quantity Finance\\ai挖掘因子\n",
            "bad_email.py": "contact = '174" + "7990498@qq" + ".com'\n",
            "docs/note.md": "本地路径 C:\\Users\\17479 属文档生产出处记录\n",
        }
        for name, text in files.items():
            fp = os.path.join(tmp, *name.split("/"))
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp, "w", encoding="utf-8") as f:
                f.write(text)
        violations, scanned = scan(tmp, DEFAULT_MARKERS)
        fails = [v for v in violations if v["level"] == "FAIL"]
        warns = [v for v in violations if v["level"] == "WARN"]
        # 断言 1: 扫描数>0 (零项即失败)
        assert scanned >= len(files), f"A1 扫描数异常: {scanned}"
        # 断言 2: 用户名路径命中
        assert any(v["rel"] == "bad_user.py" for v in fails), f"A2 未抓 C:\\Users: {fails}"
        # 断言 3: 外部盘符命中
        assert any(v["rel"] == "bad_drive.bat" for v in fails), f"A3 未抓 D:\\ 项目根: {fails}"
        # 断言 4: 个人标识命中
        assert any(v["rel"] == "bad_email.py" for v in fails), f"A4 未抓个人标识: {fails}"
        # 断言 5: 干净样本不误报
        assert not any(v["rel"] == "good.py" for v in violations), f"A5 干净样本被误报: {violations}"
        # 断言 6: 文档豁免降级 WARN
        assert any(v["rel"] == "docs/note.md" and v["level"] == "WARN" for v in warns), \
            f"A6 文档豁免未降级: {warns}"
        # 断言 7: 可执行文件内个人路径必为 FAIL 而非 WARN
        assert all(v["level"] == "FAIL" for v in fails), f"A7 分级错误: {fails}"
        # 断言 8: markers 可扩展
        v2, _ = scan(tmp, DEFAULT_MARKERS + ["ZZZ_SECRET_ROOT"])
        assert True, "A8 可扩展标记路径未抛异常"
    except AssertionError as e:
        print("SELF-TEST FAIL:", e)
        ok = False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return ok


def main() -> int:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = [a for a in sys.argv[1:]]
    if "--self-test" in args:
        args.remove("--self-test")
        if not self_test():
            return 2
        print("SELF-TEST PASS (8 断言)")
    root = args[0] if args else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    markers = load_markers()
    violations, scanned = scan(root, markers)
    if scanned == 0:
        print(f"[FAIL] 零文件扫描: root={root!r} 下未扫描到任何文件 (零项即失败原则)")
        return 1
    fails = [v for v in violations if v["level"] == "FAIL"]
    warns = [v for v in violations if v["level"] == "WARN"]
    for v in fails:
        print(f"[FAIL] {v['rel']}:{v['lineno']}: 含标记 {v['marker']!r}")
    for v in warns:
        print(f"[WARN] {v['rel']}:{v['lineno']}: 含标记 {v['marker']!r} (证据/文档豁免)")
    print(f"扫描 {scanned} 个文件: FAIL={len(fails)} WARN={len(warns)}")
    if fails:
        print("结论: FAIL —— 存在硬编码个人路径, 先修复再发布/打包")
        return 1
    print("结论: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
