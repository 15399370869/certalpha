"""Workspace HTTP boundary regression tests."""
import sys
import tempfile
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import workspace_server as ws

_is_same_local_origin = ws._is_same_local_origin
_resolve_static_target = ws._resolve_static_target


results = []


def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)


check("W1 同源localhost允许",
      _is_same_local_origin("http://localhost:8600/page", "localhost:8600"))
check("W2 同源127.0.0.1允许",
      _is_same_local_origin("http://127.0.0.1:8600", "127.0.0.1:8600"))
check("W3 其他localhost端口拒绝",
      not _is_same_local_origin("http://localhost:9999", "localhost:8600"))
check("W4 前缀伪造域名拒绝",
      not _is_same_local_origin("http://localhost:8600.evil.test", "localhost:8600"))
check("W5 DNS重绑定域名拒绝",
      not _is_same_local_origin("http://evil.test:8600", "evil.test:8600"))

with tempfile.TemporaryDirectory() as td:
    parent = Path(td)
    root = parent / "dist"
    sibling = parent / "dist_evil"
    root.mkdir()
    sibling.mkdir()
    (root / "index.html").write_text("ok", encoding="utf-8")
    (sibling / "secret.txt").write_text("secret", encoding="utf-8")
    check("W6 静态根内文件允许",
          _resolve_static_target("/index.html", root) == (root / "index.html").resolve())
    check("W7 相邻前缀目录穿越拒绝",
          _resolve_static_target("/../dist_evil/secret.txt", root) is None)

    # Provider 配置可以保存，但密钥必须只存在当前进程内存。
    old_file = ws.PROVIDERS_FILE
    try:
        ws.PROVIDERS_FILE = parent / "providers.json"
        ws._PROVIDER_KEYS.clear()
        ws._upsert_provider({"name": "demo", "base_url": "https://example.test/v1",
                             "model": "m", "api_key": "sk-secret", "active": True})
        disk = ws.PROVIDERS_FILE.read_text(encoding="utf-8")
        check("W8 provider注册表不落API Key",
              "sk-secret" not in disk and "api_key" not in disk)
        ws._activate_provider("demo")
        check("W9 当前进程仍可激活内存密钥",
              ws.Handler.llm_key == "sk-secret"
              and ws.Handler.llm_settings["has_key"] is True)
        # 模拟旧版文件，读取时应移除弱混淆/明文密钥。
        ws.PROVIDERS_FILE.write_text(
            '{"legacy":{"base_url":"https://example.test","api_key":"enc:weak"}}',
            encoding="utf-8")
        ws._load_providers()
        migrated = ws.PROVIDERS_FILE.read_text(encoding="utf-8")
        check("W10 旧版落盘密钥自动清除", "api_key" not in migrated)
    finally:
        ws.PROVIDERS_FILE = old_file
        ws._PROVIDER_KEYS.clear()
        ws.Handler.llm_key = ""
        ws.Handler.llm_settings["has_key"] = False

test_root = Path(__file__).resolve().parent
hardcoded_imports = []
for source in test_root.glob("test_*.py"):
    text = source.read_text(encoding="utf-8")
    if re.search(r"sys\.path\.insert\(0,\s*r?[\"'][A-Za-z]:[\\/]", text):
        hardcoded_imports.append(source.name)
check(f"W11 测试只导入当前解压包({hardcoded_imports or '无绝对路径'})",
      not hardcoded_imports)

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
