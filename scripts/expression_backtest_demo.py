"""Build a portable demo from verified v2 reruns; keep archived v1 results byte-for-byte."""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "certalpha_runs" / "expression_backtests"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path):
    r = read(path / "result.json")
    j = read(path / r["ledger_file"])
    old = ROOT / read(path / "rerun_of.json")["id"]
    assert read(path / "request.json") == read(old / "request.json") == r["config"]
    assert r["engine_version"] == "fast_expression_sim/v2"
    days = r["daily"]
    dates = [d["date"] for d in days]
    orders = {o["id"]: o for o in j["orders"]}
    assert len(orders) == len(j["signals"])
    for s, o in zip(j["signals"], j["orders"]):
        i = dates.index(s["date"])
        assert s["id"] == o["id"] and o["signal_date"] == s["date"]
        assert o["execution_date"] == (dates[i+1] if i+1 < len(dates) else None)
    fees = defaultdict(float)
    for e in j["executions"]:
        assert orders[e["order_id"]]["execution_date"] == e["date"]
        assert math.isclose(e["commission_cny"], .0003*e["filled_cny"])
        assert math.isclose(e["stamp_tax_cny"], (.0005 if e["side"]=="sell" else 0)*e["filled_cny"])
        fees[e["date"]] += e["commission_cny"] + e["stamp_tax_cny"]
    initial = prev = r["config"]["capital_cny"]
    assert len(days) == len(j["holding_pnl"])
    for d, p in zip(days, j["holding_pnl"]):
        date = d["date"]
        assert p["date"] == date and d["cash_cny"] >= -1e-6
        assert math.isclose(fees[date], d["fees_cny"], abs_tol=1e-7)
        assert math.isclose(prev + sum(p["by_code_cny"].values()) - fees[date], d["equity"], abs_tol=1e-6)
        assert math.isclose(d["equity"]/initial-1, d["net_return"], abs_tol=1e-10)
        prev = d["equity"]
    assert math.isclose(prev/initial-1, r["metrics"]["net_return"], abs_tol=1e-10)
    return r, old


def render(path):
    r, old = verify(path)
    cfg = r["config"]
    vals = [x["equity"]/cfg["capital_cny"] for x in r["daily"]]
    lo, hi = min(*vals,1.), max(*vals,1.)
    if lo == hi:
        lo, hi = lo-.01, hi+.01
    def y(val):
        return 170 - 145*(val-lo)/(hi-lo)
    points = " ".join(f"{75+700*i/(len(vals)-1):.2f},{y(v):.2f}" for i,v in enumerate(vals))
    axis = "".join(f'<line x1="75" x2="775" y1="{y(v)}" y2="{y(v)}" stroke="#cedcd7"/><text x="68" y="{y(v)+4}" text-anchor="end">{v:.3f}</text>' for v in (lo,(lo+hi)/2,hi))
    digest = hashlib.sha256((old/"result.json").read_bytes()).hexdigest()
    marker = dict(engine_version="fast_expression_sim/v1", source_sha256=digest, superseded_by=path.name,
                  claim="旧结果仅供历史对照，曾提前计入成交前涨跌。")
    (old/"engine_version.json").write_text(json.dumps(marker,ensure_ascii=False,indent=2),encoding="utf8")
    m = r["metrics"]
    return f"""<section><h2>{cfg['start']} 至 {cfg['end']}</h2>
    <p>{r['n_days']} 个交易日　累计净收益 <b>{m['net_return']:.2%}</b>　最大回撤 <b>{m['max_drawdown']:.2%}</b>　期末权益 <b>{m['final_equity']:,.2f} 元</b></p>
    <svg viewBox="0 0 800 200" role="img" aria-label="单位净值折线图"><title>单位净值（初始为 1）</title>{axis}
    <polyline fill="none" stroke="#08786b" stroke-width="2" points="{points}"/>
    <text x="75" y="193">{cfg['start']}</text><text x="775" y="193" text-anchor="end">{cfg['end']}</text></svg>
    <details><summary>查看参数和证据</summary><p>公式 <code>{escape(cfg['factors'][0]['expression'])}</code>。股票池 {escape(cfg['universe'])}，初始本金 {cfg['capital_cny']:,.0f} 元，前 {cfg['top_n']} 只，每 {cfg['rebalance_days']} 个交易日调仓。</p>
    <p>本次编号 <code>{path.name}</code>，历史编号 <code>{old.name}</code>。原始记录见 <a href="{path.name}/result.json">逐日权益</a>、<a href="{path.name}/ledger.json">四类账本</a>。离线单独分享本页可查看图表，原始记录链接需要同目录下对应文件。</p></details></section>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--publish", action="store_true", help="publish the audited HTML to the local workbench")
    args = ap.parse_args()
    if not all(re.fullmatch(r"bt_[a-f0-9]{16}", x) for x in args.ids):
        ap.error("invalid backtest ID")
    sections = "".join(render(ROOT/x) for x in args.ids)
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CertAlpha · 表达式回测复核</title>
    <style>*{box-sizing:border-box}body{font:16px/1.7 system-ui,sans-serif;background:#f1f5f4;color:#162d2a;max-width:970px;margin:0 auto;padding:32px 18px}h1{font-size:30px}h2{font-size:21px}small{letter-spacing:1px;color:#09665b}section{background:white;border:1px solid #cddbd7;padding:12px 24px 20px;margin:18px 0;border-radius:12px}svg{width:100%;height:auto;font:12px system-ui}b,a{color:#08685c}code{overflow-wrap:anywhere}summary{cursor:pointer}</style>
    <small>CertAlpha / 研究回测 / 引擎 v2</small><h1>收盘成交后的组合净值</h1>
    <p>信号日收盘生成订单，次日收盘先结算旧仓收益，再成交并扣费。图中两段区间重叠，仅供展示，不构成两次独立验证。双边佣金 0.03%，卖出印花税 0.05%，未计滑点及市场冲击，不含样本外或容量认证。</p>""" + sections + "</html>"
    if len(args.ids) == 1:
        html = html.replace("图中两段区间重叠，仅供展示，不构成两次独立验证。","本图仅展示单一区间的历史模拟。")
    (ROOT/"teacher_demo_v2.html").write_text(html,encoding="utf8")

    if args.publish:
        live = html
        for ident in args.ids:
            live = live.replace(f'{ident}/result.json', f'/api/workspace/backtest/{ident}')
            live = live.replace(f'、<a href="{ident}/ledger.json">四类账本</a>', '')
        live = live.replace("离线单独分享本页可查看图表，原始记录链接需要同目录下对应文件。", "逐笔账本在本机研究目录中保留。")
        for folder in ("public", "dist"):
            dest = ROOT.parents[1]/"webapp-ui"/folder/"expression-close-v2.html"
            tmp = dest.with_suffix(".html.tmp")
            tmp.write_text(live,encoding="utf8")
            tmp.replace(dest)
