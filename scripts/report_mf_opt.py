"""Build the offline report and check the source bindings of each trial."""
import gzip
import json
from pathlib import Path
import pandas as pd
import numpy as np
from certalpha.mf_opt import paired_replays
from certalpha.trade_journal import validate_journal
from scripts.prepare_mf_opt import ROOT,read,digest
from scripts.report_mf_cost_study import STYLE,table

labels=dict(manual="手动",industry="行业中性",matched="同池手动",roe="加入 ROE",
            cfp="加入经营现金流收益率",bp="加入账面市值比",mix="三项基本面混合")
labels.update({s+"_"+k:labels[s]+" · "+v for s in ["industry","manual"]
               for k,v in [("plain","原始"),("buffer","保留前 45"),("band","小额免调"),("both","同时应用")]})


def load(tag):
    path=ROOT/tag
    if (path/"audit.json").exists():
        audit=read(path/"audit.json")
        for file,sha in audit.get("files",audit).items():
            if digest(path/file if "files" in audit else Path(file))!=sha:
                raise ValueError("changed result: "+file)
    nav=pd.read_csv(path/"nav.csv",index_col=0)
    stats=pd.read_csv(path/"summary.csv",index_col=0)
    if not nav.columns.equals(stats.index):
        raise ValueError("unmatched methods")
    for key in stats.index:
        with gzip.open(path/f"{key}.json.gz","rt",encoding="utf8") as f:
            obj=json.load(f)
        j=obj["trade_journal"]
        validate_journal(j)
        equity=pd.Series({r["date"]:r["equity_cents"] for r in j["daily"]})
        initial=j["initial_cash_cents"]
        equity.loc[j["initial_date"]]=initial
        np.testing.assert_allclose(nav[key],equity.loc[nav.index]/initial,atol=1e-11,rtol=0)
        t=pd.DataFrame(j["trades"])
        total=t[["commission_cents","stamp_tax_cents","slippage_cents","impact_cents"]].sum().sum()/100
        filled=(t.ref_price_cents*t.fill_qty).sum()/initial
        np.testing.assert_allclose([stats.loc[key,"net"],stats.loc[key,"turnover"],stats.loc[key,"cost"]],
            [nav[key].iloc[-1]-1,filled,total],atol=1e-9,rtol=0)
        if obj["execution_data_quality"]["problems"] or not j["complete"]:
            raise ValueError("incomplete execution")
        checks.append(dict(group=tag,method=key,trades=len(t),sessions=len(nav)-1,journal_sha256=j["sha256"]))
    curves[tag]=dict(days=nav.index.tolist(),values=nav.to_dict("list"))
    return stats,nav


def perf(tag, stats):
    return table("方案 净收益 指数超额 最大回撤 双边换手 成本/元 成交笔数",[
        [labels[k], f"{r.net:+.2%}",f"{100*r.excess:+.2f} pp",f"{r.mdd:.2%}",
        f"{r.turnover:.2f}×",f"{r.cost:,.0f}",int(r.fills)] for k,r in stats.iterrows()])+(
        f'<p><a href="{tag}/summary.csv">完整统计</a>　<a href="{tag}/paired.csv">配对区间</a>　'
        f'<a href="{tag}/nav.csv">每日净值</a></p>')


checks=[]
curves={}


def build():
    entries={k:load(k) for k in ("replay_turnover","replay_ten","secondary_hs300_cash",
        "secondary_hs300_later","secondary_zz1000_cash","replay_finance","replay_snapshot")}
    pd.DataFrame(checks).to_csv(ROOT/"verified.csv",index=False)
    five,nav=entries["replay_turnover"]
    ten,nav10=entries["replay_ten"]
    both=nav10.join(nav[["industry_plain","manual_plain"]])
    freq=paired_replays(both,[("industry","industry_plain"),("manual","manual_plain")],10)
    freq["net_10"]=freq.after.map(both.iloc[-1]-1)
    freq["net_5"]=freq.before.map(both.iloc[-1]-1)
    freq.to_csv(ROOT/"frequency.csv",index=False)
    versions=pd.read_csv(ROOT/"replay_snapshot/versions.csv")
    snap=entries["replay_snapshot"][0]
    header=f"""<header><small>CERTALPHA　 /　多因子组合研究　 ·　2026.12.12</small>
    <h1>降低换手，能否提高净收益？</h1>
    <p>量价反转与背离因子按 30/70 合成。初始资金 100 万元，目标 30 只，成交参与率上限 1%。</p>
    <div class="cards"><div>行业中性 · 两项交易约束节省<b>13,705 元</b></div>
    <div>较早沪深 300 · 中性化净收益差<b>−15.99 个百分点</b></div>
    <div>快照同池 · ROE 净收益差<b>{(snap.loc['roe','net']-snap.loc['matched','net'])*100:+.2f} 个百分点</b></div></div>
    </header>
    <section><h2>沿时间查看两条净值曲线</h2>
    <p>可选择实验和两个方案。每条线从 1 开始，期末按收盘价估值。不同实验的样本范围与日期见下表。</p>
    <select id="group" aria-label="实验"></select>　<select id="left" aria-label="蓝绿色曲线"></select>　<select id="right" aria-label="橙色曲线"></select>
    <div id="legend"></div><svg id="plot" viewBox="0 0 960 285" role="img" aria-label="净值比较"></svg>
    <input type="range" id="day" aria-label="每日净值" min="0"><output id="values"></output></section>"""
    body="""<section><h2>01　持仓缓冲的效果取决于原始信号</h2>
    <p>2024-12-09 至 2026-09-22，沪深 300，每 5 日调仓，共 87 期。行业中性组单用排名缓冲节约最多，同时使用两项规则的净收益最高。原始手动组使用缓冲后，成本下降但净收益恶化。四种交易规则的对照均使用调仓前真实模拟持仓。</p>"""
    body+=perf("replay_turnover",five.sort_index())
    body+="""<p>前 45 名中已有持仓优先保留至 30 只，余位按分数补足。小额免调将已有权重与 1/30 相差不足 0.5 个百分点的股票锁定，其余目标等分余额。该规则控制初始偏差。重新分配后手动双约束组有 1 次小于阈值的目标微调，详见 <a href="replay_turnover/decisions.csv">逐期记录</a>。停牌、整手、资金与成交限制仍由执行器处理。</p>
    <p>行业中性双约束相对原方案，平均每期净增 2.27 bp，配对 95% 区间为 [−5.54, +10.02] bp。不能确定收益方向。</p></section>
    <section><h2>02　行业中性化在较早区间反向</h2><p>每 10 个交易日调仓，原始权重与行业中性化均不加缓冲。第一列日期限定各自实验，收益差以百分点计。每组独立对照，不跨行相减。</p>"""
    rows=[]
    for k,n in [("secondary_hs300_cash","沪深 300 · 较早"),("secondary_hs300_later","沪深 300 · 较早延后"),
                ("replay_ten","沪深 300 · 近期"),("secondary_zz1000_cash","中证 1000 · 近期")]:
        s=entries[k][0]
        r=s.loc["industry"]
        p=pd.read_csv(ROOT/k/"paired.csv").iloc[0]
        rows.append([f'<a href="{k}/summary.csv">{n}</a>',r.start[:10]+" 至 "+r.end[:10],int(r.periods),
            f"{s.loc['manual','net']:+.2%}",f"{r.net:+.2%}",f"{100*p.delta:+.2f} pp",
            f"[{p.net_ci_low*10000:+.1f}, {p.net_ci_high*10000:+.1f}]"])
    body+=table("股票池 日期 期数 手动 行业中性 净收益差 每期差95%区间/bp",rows)
    body+="""<p>原始预热窗口遇成分股停牌缺行情，保留两次阻断记录。较早沪深 300 与近期中证 1000 采用项目已有的 20 日现金预热方案，逐日验证无成交、现金不变并剔除预热期。沪深 300 另延后两个调仓期按外部历史预热再跑，方向一致。中证 1000 的旧成分链在 480 日均多出 001872，改用经摘要核验的独立日终名单，每日 1,000 只。</p>
    <h3>同起止日期的 5 日与 10 日对照</h3>
    <p>2024-12-09 至 2026-09-15。仅用两组都完成的 43 个十日区间，按相同日期重算。<a href="frequency.csv">配对数据</a></p>"""
    body+=table("信号 5日调仓 10日调仓 10日减5日 每10日差95%区间/bp",[
        [labels[r.after],f"{r.net_5:+.2%}",f"{r.net_10:+.2%}",f"{r.delta*100:+.2f} pp",
        f"[{r.net_ci_low*10000:+.1f}, {r.net_ci_high*10000:+.1f}]"] for r in freq.itertuples()])
    body+="""<p><a href="stability.csv">六组 Rank ICIR 与分块区间</a>　<a href="stability_by_date.csv">逐期信号记录</a>。信号比较使用含完整标签的各自最长区间。中证 1000 的联合执行快照止于 9 月 11 日，最后一个完整十日持有期止于 9 月 1 日。</p></section>
    <section><h2>03　基本面数据版本与股票覆盖</h2>
    <p>2024-12-09 至 2026-09-08，共 85 期，同一版本内部各组用同一批股票。原组合占 2/3，追加因子占 1/3，混合组的三项基本面等权。已公告财报额外滞后一个交易日。账面市值比用归母净资产除以总市值，经营现金流收益率用滚动四季经营现金流除以总市值。</p>
    <p>旧加载器按股票和披露日去重，可能遗漏同日不同报告期。冻结快照保留这些报告期。两条数据路径各自保留风险隔离，旧路径记录 20 只股票的 388 条字段级异常。样本平均从 195.0 只变为 280.2 只，跨版本差异同时包含数值与选股范围的变化。</p>
    <h3>保留同日各报告期的冻结快照</h3>"""+perf("replay_snapshot",snap)
    body+='<h3>两种财报口径的同日期核对</h3>'
    body+=table("口径 方案 扣费收益 相对同池手动 每5日差95%区间/bp",[
        ["原加载器" if r.source=="original" else "冻结快照",labels[r.model],f"{r.net:+.2%}",
         f"{100*r.gain:+.2f} pp",f"[{1e4*r.net_ci_low:+.1f}, {1e4*r.net_ci_high:+.1f}]"]
        for r in versions.itertuples()])
    body+="""<p><a href="replay_snapshot/versions.csv">同日期版本对照</a>　<a href="replay_finance/summary.csv">原加载器完整 87 期</a>　<a href="replay_snapshot/support.csv">每期覆盖统计</a></p></section>
    <section><h2>证据范围</h2><p>本地 CSMAR 与 index-pit-v1 历史研究。协议 portfolio_execution@6.0.0，T 日收盘选股，次日开盘参考价撮合。计入公司行动、佣金、印花税、价差、滑点和冲击。指数为对应价格指数，组合含已处理股息。双边换手为累计成交参考金额除以初始资金。1 pp 为 1 个百分点，1 bp 为 0.01 个百分点。</p>
    <p>所有区间按配对的连续 8 期循环分块抽样 10,000 次，未校正多重比较。历史成分发布时刻、开盘成交与账户级结算均未取得独立认证。这些试验用于研究，不修改运行策略或模拟账户。</p>
    <a href="verified.csv">账本核验</a>　<a href="README.md">复跑说明</a>　<a href="roster.json">成分差异</a></section>"""
    return STYLE+header+body+"<script>const curves="+json.dumps(curves)+",names="+json.dumps(labels)+";"+JS+"</script></html>"

JS="""
const el=id=>document.getElementById(id),group=el('group'),left=el('left'),right=el('right'),slider=el('day');
const titles=['5 日调仓 · 交易约束','10 日调仓 · 沪深 300','较早沪深 300','较早沪深 300 · 延后','近期中证 1000','原始基本面','基本面冻结快照'];
function options(e,keys,n){e.innerHTML=keys.map((k,i)=>'<option value="'+k+'">'+n[i]+'</option>').join('');}
options(group,Object.keys(curves),titles);
function draw(){
  const data=curves[group.value],keys=[left.value,right.value];
  const colors=['#006f63','#b3531e'],values=keys.flatMap(k=>data.values[k]);
  const lo=Math.floor(10*Math.min(...values))/10,hi=Math.ceil(10*Math.max(...values))/10;
  const x=i=>54+850*i/Number(slider.max),y=v=>248-225*(v-lo)/(hi-lo);
  let svg='';
  for(let i=0;i<=5;i++){
    const v=lo+i*(hi-lo)/5,j=Math.round(i*Number(slider.max)/5);
    svg+='<path d="M54 '+y(v)+'H904" stroke="#d9e4e5"/><text x="4" y="'+(y(v)+5)+'">'+v.toFixed(2)+'</text>';
    svg+='<text x="'+(x(j)-30)+'" y="276">'+data.days[j].slice(0,7)+'</text>';
  }
  keys.forEach((k,i)=>svg+='<polyline points="'+data.values[k].map((v,j)=>x(j)+','+y(v)).join(' ')+'" stroke="'+colors[i]+'" fill="none" stroke-width="2.2"/>');
  el('plot').innerHTML=svg+'<path d="M'+x(+slider.value)+' 23V248" stroke="#8295aa" stroke-dasharray="5 4"/>';
  el('legend').innerHTML=keys.map((k,i)=>'<span style="color:'+colors[i]+'">━ '+names[k]+'</span>').join('　　 ');
  el('values').textContent=data.days[slider.value]+'　'+keys.map(k=>names[k]+' '+data.values[k][slider.value].toFixed(4)).join('　');
}
function reset(){
  const data=curves[group.value],keys=Object.keys(data.values);
  for(const e of [left,right])options(e,keys,keys.map(k=>names[k]));
  left.value=keys.includes("industry_both")?"industry_both":keys[1];
  right.value=keys.includes("industry_plain")?"industry_plain":keys[0];
  slider.max=data.days.length-1;slider.value=slider.max;draw();
}
group.onchange=reset;left.onchange=draw;right.onchange=draw;slider.oninput=draw;reset();
"""


if __name__=="__main__":
    (ROOT/"report.html").write_text(build(),encoding="utf8")
