"""Build a self-contained Chinese report from the verified study directory."""
import argparse
import json
from pathlib import Path
import pandas as pd

NAMES = dict(equal="等权", manual="手动 30/70", rolling="滚动 ICIR", shrunk="收缩 ICIR",
             rolling_cap="滚动 · 限权", rolling_limit="滚动 · 限权与变动",
             shrunk_cap="收缩 · 限权", shrunk_limit="收缩 · 限权与变动",
             manual_matched="手动同池", industry="行业中性", size="市值中性", vol="波动中性",
             joint="联合中性", equal_matched="等权同池", abc="加入低波动", lowvol="仅低波动")


def table(head, rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in head.split())
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)
            +'</tr>' for row in rows)+'</tbody></table></div>')


def render(out):
    s = pd.read_csv(out/"summary.csv",index_col="method")
    v = pd.read_csv(out/"verified.csv",index_col="method")
    p = pd.read_csv(out/"paired.csv")
    nav = pd.read_csv(out/"nav.csv",index_col="date")
    d = pd.read_csv(out/"signals.csv")
    if not v.index.equals(s.index) or not v.status.eq("PASS").all():
        raise ValueError("verification required")
    run = json.loads((out/"run.json").read_text())
    bench = run["benchmark"]
    index_name = {"000300":"沪深 300 价格指数","H00300":"沪深 300 全收益指数"}[bench]
    names = NAMES | {bench:index_name}
    period = int(v.periods.iloc[0])
    def performance(keys):
        return table("方案 ICIR 毛收益 净收益 指数超额 最大回撤 信息比率 双边换手 总成本/元 未成交", [
            [names[k], f"{r.icir:.4f}", f"{r.gross_return:.2%}", f"{r.net_return:.2%}",
             f"{r.index_excess:+.2%}", f"{r.mdd:.2%}", f"{r.index_ir:.2f}",
             f"{r.turnover:.2f}×", f"{r.total_cny:,.0f}", f"{r.unfilled_weight:.2%}"]
            for k,r in s.loc[keys].iterrows()])
    weight_keys = "rolling rolling_cap rolling_limit shrunk shrunk_cap shrunk_limit".split()
    neutral_keys = "manual_matched industry size vol joint".split()
    body = f"""<header><small>CERTALPHA &nbsp; / &nbsp; 多因子研究 &nbsp; • &nbsp; 日线模拟</small>
    <h1>不同合成方式，扣费后表现如何？</h1>
    <p>{nav.index[0]} 至 {nav.index[-1]}　·　沪深 300 历史成分　·　{period} 期　·　每 5 日调仓　·　Top 30 等资金</p>
    <div class="cards"><div>同期{index_name}<b>{nav[bench].iloc[-1]-1:+.2%}</b></div>
    <div>手动相对等权净收益差<b>{100*s.loc['manual','equal_excess']:+.2f} 个百分点</b></div>
    <div>逐笔核验通过<b>{len(v)} 组 / {v.fills.sum():,} 笔</b></div></div></header>
    <section><h2>01　同条件比较</h2>
    <p>选择任意方案，与等权和指数对照。净值从 1 开始，含费用和已入账公司行动，期末按收盘价估值。</p>
    <select id="method" aria-label="选择比较方案">""" + "".join(
        f'<option value="{k}" {"selected" if k=="manual" else ""}>{name}</option>'
        for k,name in NAMES.items()) + """</select>
    <div id="legend"></div><svg id="plot" viewBox="0 0 960 285" role="img" aria-label="组合净值与指数"></svg>
    <input id="day" aria-label="查看交易日净值" type="range" min="0"><output id="values"></output>
    """+performance(["equal","manual","rolling","shrunk"])+"""
    <p>手动权重按 A 30%、B 70%。滚动权重使用最近 60 个已到期的日度 Rank IC，末笔标签在信号日收盘到期。负 ICIR 置零，两者均非正时回到等权。收缩方案将滚动与等权各取一半。</p></section>
    <section><h2>02　限制因子集中度和变动</h2>
    <p>先将单个因子权重限制在 70% 以内，再从上期实际权重出发，单次最多变动 10 个百分点。初始权重各半。因子权重变化与股票成交换手分别统计。</p>""" + performance(weight_keys)
    body += table("方案 单因子最高 相邻期最大变化 平均变化 相对原方法净收益差", [
        [names[k],f"{r.max_factor:.1%}",f"{r.max_change*100:.2f} pp",f"{r.mean_change*100:.2f} pp",
         f"{(r.net_return-s.loc[k.split('_')[0],'net_return'])*100:+.2f} pp"]
        for k,r in s.loc[weight_keys].iterrows()])
    body += """</section><section><h2>03　控制行业、市值与波动率</h2>
    <p>对手动原分数按日做含截距的截面回归，按残差选股。行业按申万 2021 的生效日归组，取 P0218 前两位。市值取当日总市值的自然对数，波动率取过去 20 个日收益的样本标准差。五组共用完整截面。</p>""" + performance(neutral_keys)
    body += table("方案 最小样本 行业偏离 市值偏离 波动偏离", [
        [names[k],int(r.min_stocks),f"{r.industry_tv:.2%}",f"{r.abs_size:.3f} σ",f"{r.abs_vol:.3f} σ"]
        for k,r in s.loc[neutral_keys].iterrows()])
    body += """<p>暴露按各期目标 Top 30 对同日候选池计算后取平均。行业偏离是行业权重差绝对值之和的一半，风格偏离是截面标准分均值的绝对值。中性化作用于分数，持仓仍可能带有风格偏离。</p></section>
    <section><h2>04　加入不同逻辑的低波动因子</h2>
    <p>A 为 20 日反转叠加量价背离，B 为 5 日量价背离的 10 日平滑，C 为负 20 日波动率。按历史成分做截面百分位排名，比较同池的 A/B 等权、A/B/C 等权以及单独 C。低波动仍源于价格，经济解释不同，可能有信号重叠。</p>""" + performance(["equal_matched","abc","lowvol"])
    body += """</section><section><h2>配对差值与不确定性</h2>
    <p>差值一律为左列减右列。净收益差覆盖整个区间，右侧收益区间对应平均每 5 日差值。成对循环抽取连续 8 期，重复 10,000 次。区间跨零时，样本无法确定方向。区间未经多重比较校正。</p>"""
    body += table("方案 对照 ΔICIR 净收益差 每期差/bp 每期差95%区间/bp", [
        [names[r.after],names[r.before],f"{r.delta_icir:+.4f}",f"{100*r.excess:+.2f} pp",
         f"{1e4*r.net_mean_delta:+.2f}",f"[{1e4*r.net_ci_low:+.2f}, {1e4*r.net_ci_high:+.2f}]"]
        for r in p.itertuples()])
    body += """</section><section><h2>逐笔成交与成本拆分</h2><p>金额单位为元，阻断次数按尝试计。点击方案名可打开完整压缩账本。</p>"""
    body += table("方案 成交笔数 佣金 印花税 价差 滑点 冲击 阻买/阻卖", [
        [f'<a href="{k}.json.gz">{names[k]}</a>',f"{r.fills:,}", *[f"{r[t+'_cny']:,.2f}" for t in
        ("commission","stamp_tax","spread","slippage","impact")], f"{r.blocked_buy_count}/{r.blocked_sell_count}"]
        for k,r in s.iterrows()])
    body += f"""<p>起始 100 万元，参与率上限 1%，每手 100 股，佣金万分之 2.5、最低 5 元，卖出印花税万分之 5。单边半价差 2 bp、滑点 3 bp，另计冲击。双边换手为累计成交参考金额除以初始资金。未成交为最终取消和仍挂单的参考金额占委托金额比。</p>
    <p>净超额为净收益减同期指数收益。信息比率取日收益差均值除以样本标准差，再乘 √252。ICIR 按各期 Rank IC 计算，未年化。1 pp 为 1 个百分点，1 bp 为 0.01 个百分点。</p></section>
    <section><h2>样本边界与复核</h2>
    <p>数据取自本地 CSMAR。原 92 期中，2026-09-30 起 601059 出现行情及状态缺口，10 月 8 日起 ST 状态整体缺失，价格指数也只到 9 月 30 日。主表保留缺口前的完整调仓期。实际可评分股票最少 {int(s.min_stocks.min())} 只。</p>
    <p>协议 portfolio_execution@6.0.0 使用次日开盘参考价、信号日已知的历史成交量和执行日全天一字板代理。停牌持仓沿用最近可见收盘价估值。历史成分按事件重建，历史公告时点、真实开盘成交和账户级分红结算未获独立认证。价格指数不含分红，组合计入已处理分红。本次为历史探索，不能作为独立样本外证明。</p>
    <p>"""+"　".join(f'<a href="{path}">{label}</a>' for path,label in [
        ("summary.csv","汇总表"),("signals.csv","逐期权重与目标"),("nav.csv","每日净值"),
        ("paired.csv","全部配对区间"),("verified.csv","账本复核"),("quality.json","执行质量"),("run.json","版本指纹")])+"</p></section>"
    chart = dict(days=list(nav.index),nav=nav.to_dict("list"),names=names,benchmark=bench)
    return STYLE + body + '<script>const data=' + json.dumps(chart,ensure_ascii=False) + ';' + PLOT + '</script>'

STYLE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CertAlpha · 多因子扣费对照</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font:15px/1.7 system-ui,"Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums;color:#172f46;background:#f1f5f6;max-width:1150px;margin:28px auto;padding:0 12px}
section,header{border-radius:16px;background:white;margin:18px 0;padding:24px 30px}
header{background:#11344d;color:white}header p,small{color:#bbdada}
.cards{display:flex;gap:18px;flex-wrap:wrap}.cards div{flex:1;min-width:200px;border-top:1px solid #6990a0;padding:14px 0 0}
b{display:block;font-size:24px;color:#9be3d6}h1,h2{line-height:1.35;margin:8px 0}h2{font-size:21px}
.scroll{overflow:auto;margin:18px 0}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px}
td,th{padding:10px;text-align:right;border-bottom:1px solid #e0ebef}td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:white}
th,th:first-child{background:#e5f0f1;color:#285568;font-weight:600}tr:hover td{background:#f3f9f9}
p{color:#456071}a{color:#006d69}select{font:inherit;border-radius:8px;padding:6px 10px}svg,input,output{width:100%;display:block}input{accent-color:#05786c}#legend,output{margin:10px 0;font-size:14px}
@media(max-width:680px){body{margin:10px auto}header,section{padding:16px}h1{font-size:24px}}
</style>"""

PLOT = """
const el=id=>document.getElementById(id),slider=el('day'),picker=el('method');
slider.max=data.days.length-1;slider.value=slider.max;
function draw(){
  const colors=['#006f63','#b3531e','#405690'];
  const keys=[...new Set([picker.value,'equal',data.benchmark])];
  const arr=keys.flatMap(k=>data.nav[k]);
  const lo=Math.floor(10*Math.min(...arr))/10,hi=Math.ceil(10*Math.max(...arr))/10;
  const x=i=>54+882*i/Number(slider.max),y=v=>248-225*(v-lo)/(hi-lo);
  let svg='';
  for(let i=0;i<=5;i++){
    const v=lo+i*(hi-lo)/5;
    svg+='<path d="M54 '+y(v)+'H936" stroke="#d9e4e5"/><text x="4" y="'+(y(v)+5)+'" fill="#496477">'+v.toFixed(2)+'</text>';
    const j=Math.round(i*Number(slider.max)/5);
    svg+='<text x="'+(x(j)-30)+'" y="276" fill="#496477">'+data.days[j].slice(0,7)+'</text>';
  }
  keys.forEach((k,i)=>svg+='<polyline points="'+data.nav[k].map((v,j)=>x(j)+','+y(v)).join(' ')+'" stroke="'+colors[i]+'" fill="none" stroke-width="2.2"/>');
  el('plot').innerHTML=svg+'<path d="M'+x(+slider.value)+' 23V248" stroke="#8295aa" stroke-dasharray="5 4"/>';
  el('legend').innerHTML=keys.map((k,i)=>'<span style="color:'+colors[i]+'">━ '+data.names[k]+'</span>').join('　　 ');
  el('values').textContent=data.days[slider.value]+'　'+keys.map(k=>data.names[k]+' '+data.nav[k][slider.value].toFixed(4)).join('　');
}
picker.onchange=draw;slider.oninput=draw;draw();
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    out = parser.parse_args().out
    (out/"report.html").write_text(render(out)+"</html>",encoding="utf8")
