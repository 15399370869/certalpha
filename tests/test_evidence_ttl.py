# -*- coding: utf-8 -*-
"""G-TTL 族: 90 天过期门禁 (第二阶段第 1 项, 用户方案 2026-10-06).

G-TTL1 第 89 天 valid
G-TTL2 第 90 天 warn
G-TTL3 第 91 天 expired (refresh_required)
G-TTL4 renew 后恢复 valid + 台账含新旧哈希
另: fail-closed(无显式日期走 mtime)、真实证据库扫描冒烟、gate 结构、
    confirm 门禁接线(workspace_server 预检函数)。
"""
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha import evidence_ttl as et  # noqa: E402

NOW = datetime(2026, 10, 6)


def test_gtlt1_89_days_valid():
    assert et.freshness(89) == "valid"


def test_gtlt2_90_days_warn():
    assert et.freshness(90) == "warn"


def test_gtlt3_91_days_expired():
    assert et.freshness(91) == "expired"


def _touch(p: Path, days_ago: int):
    ts = (NOW - timedelta(days=days_ago)).timestamp()
    os.utime(p, (ts, ts))


def test_gtlt3b_record_with_injected_now(tmp_path):
    """文件名日期=内容日期; 91 天前的内容 → expired (mtime 新不算核验)."""
    f = tmp_path / "papermine_2026-07-07.md"
    f.write_text("# 卡\n", encoding="utf-8")
    _touch(f, 0)                      # 今天刚复制过(mtime 新)
    rec = et._record_for(f, "kb_card", NOW, None)
    assert rec.source == "name"       # 内容日期优先
    assert rec.age_days == 91 and rec.status == "expired"
    # 对照: 89 天内容 → valid
    f2 = tmp_path / "papermine_2026-07-09.md"
    f2.write_text("# 卡\n", encoding="utf-8")
    rec2 = et._record_for(f2, "kb_card", NOW, None)
    assert rec2.status == "valid"


def test_gtlt3c_failclosed_no_explicit_date(tmp_path):
    """无显式日期 → mtime 是唯一新鲜事实; 旧文件 fail-closed 过期."""
    f = tmp_path / "evidence_blob.md"
    f.write_text("x", encoding="utf-8")
    _touch(f, 120)
    rec = et._record_for(f, "kb_card", NOW, None)
    assert rec.source == "mtime" and rec.status == "expired"
    _touch(f, 3)
    rec2 = et._record_for(f, "kb_card", NOW, None)
    assert rec2.status == "valid"


def test_gtlt4_renew_restores_valid(tmp_path):
    f = tmp_path / "papermine_2026-01-01.md"
    f.write_text("# 旧证据\n", encoding="utf-8")
    _touch(f, 280)
    assert et._record_for(f, "kb_card", NOW, None).status == "expired"
    # 续期: 核验人/原因/新旧哈希
    out = et.renew(str(f), verifier="user", reason="季度复核",
                   now=datetime(2026, 10, 6))
    assert out["renewals"] == 1 and out["new_hash"]
    sc = et.load_sidecars(tmp_path)
    assert sc[str(f)]["verified_at"] == "2026-10-06"
    rec = et._record_for(f, "kb_card", NOW, sc)
    assert rec.source == "sidecar" and rec.status == "valid"
    # 台账 JSONL 落盘且含新旧哈希
    ledger = tmp_path / "evidence_renewals.jsonl"
    assert ledger.exists()
    row = json.loads(ledger.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert row["verifier"] == "user" and "old_hash" in row and "new_hash" in row


def test_gtlt4b_renew_twice_accumulates(tmp_path):
    f = tmp_path / "x.md"
    f.write_text("x", encoding="utf-8")
    et.renew(str(f), "a", "r1", now=NOW)
    out = et.renew(str(f), "b", "r2", now=NOW + timedelta(days=1))
    assert out["renewals"] == 2


def test_scan_smoke_real_evidence_base():
    """真实库扫描: 五类至少命中 field_map/hypothesis, 结构完整."""
    recs = et.scan(now=NOW)
    assert len(recs) > 0
    kinds = {r.kind for r in recs}
    assert "field_map" in kinds
    for r in recs[:5]:
        assert r.status in ("valid", "warn", "expired", "exempt")
        assert r.verified_at and r.age_days >= 0
        if r.status == "exempt":
            assert r.expires_at == ""   # 豁免类不设到期日 (裁定§5.1)
        else:
            assert r.expires_at


def test_gate_shape_and_status_transitions():
    g1 = et.gate(now=NOW)
    assert set(g1) >= {"ttl_days", "n_total", "n_expired", "status",
                       "by_kind", "expired", "checked_at"}
    assert g1["ttl_days"] == 90
    # 分层 TTL 导出 (裁定§5.1): article 豁免, 其余 90
    assert g1["category_ttl"]["article"] is None
    assert g1["category_ttl"]["kb_card"] == 90
    assert g1["n_total"] == (g1["n_valid"] + g1["n_warn"]
                             + g1["n_expired"] + g1["n_exempt"])
    if g1["n_expired"]:
        assert g1["status"] == "expired"
    for row in g1["expired"]:
        assert row["age_days"] > 90


def test_confirm_gate_helper():
    """confirm 启动门禁: 过期 → 拒绝并给出 refresh_required 指引."""
    from certalpha.evidence_ttl import confirm_gate
    g = et.gate(now=NOW)
    out = confirm_gate(g)
    if g["n_expired"]:
        assert not out["allowed"] and "refresh" in out["reason"]
    else:
        assert out["allowed"]


def test_exempt_article_not_aged_out(tmp_path):
    """裁定§5.1: 文献/文章笔记豁免 90 天 — 280 天仍 exempt, 不入阻断."""
    f = tmp_path / "papermine_2020-01-01.md"
    f.write_text("# 老文献\n", encoding="utf-8")
    _touch(f, 280)
    rec = et._record_for(f, "article", NOW, None)
    assert rec.status == "exempt" and rec.expires_at == ""
    assert rec.age_days > 90          # 年龄照记, 只是不判过期


def test_reading_notes_classified_as_article(tmp_path):
    """裁定换代: reading_notes_*.md 归 article (豁免), 不再落 kb_card 90天."""
    f = tmp_path / "reading_notes_2026-01-01.md"
    f.write_text("# 读记\n", encoding="utf-8")
    assert et._classify(f.name, str(tmp_path)) == "article"


def test_kb_card_still_90_days(tmp_path):
    """对照: kb_card 维持 90 天档 (裁定未放宽)."""
    assert et.CATEGORY_TTL["kb_card"] == 90
    assert et.CATEGORY_TTL["data_source"] == 90
    assert et.CATEGORY_TTL["field_map"] == 90


if __name__ == "__main__":
    import pytest

    class _Counter:
        def __init__(self):
            self.passed = self.total = 0

        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)

    counter = _Counter()
    r = pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
                    plugins=[counter])
    print(f"\n== 汇总: {counter.passed} / {counter.total} ==")
    sys.exit(r)

