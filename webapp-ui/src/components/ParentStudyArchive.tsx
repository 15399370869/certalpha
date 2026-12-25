import records from '../data/parentStudyReferences.json'

export function ParentStudyArchive() {
  return <details className="rounded border border-line p-3 text-sm">
    <summary className="cursor-pointer font-semibold">历史研究归档 · 不参与本轮 Co-STEER 选择</summary>
    <p className="my-2 text-xs text-muted">CSMAR 全市场按股票代码模 17 取固定子集，每日应用成员条件。下列六个父实验使用同一五日标签，均未通过 2019–2021 年探索预筛。它们仅在这组协议内互为参考，不会加入当前股票池的生成请求。</p>
    <p className="my-2"><strong>当时的窗口对照 · 二十日反转与十六日反转</strong></p>
    <p className="text-xs">二十日反转在六个父实验中 RankIC 最高。相邻的十六日公式 <code>rank(delay(close,16)/close)</code> 在 2022 年初至 2023-08-07 的开发验证中，与固定 60 日趋势等权后，相对趋势基线平均每五日净增量为 +0.665 个百分点。12 个公式校正后下界为 −0.094 个百分点，值得冻结复核，尚不能据此选为赢家。</p>
    <p className="my-2 text-xs">用五日反转检验缩短窗口是否改变结果，用五日相对成交量检验不同机制。下列编号仅在这组历史实验内有效。</p>
    <ul>{records.map(r => <li key={r.id} className="border-t border-line py-2">
      <strong>{r.name}</strong><span className="ml-2 text-xs text-muted">{r.id}</span>
      <code className="block break-all">{r.expression}</code>
      <p className="text-xs">RankIC {r.metrics.rankic} · ICIR {r.metrics.icir} · {r.start} 至 {r.end}</p>
    </li>)}</ul>
    <p className="text-xs text-muted">5 日和 20 日动量分别是同窗口反转的反向排序，用于核对信号方向。成交量提供不同机制的对照。指标区间会随窗口预热而变化。</p>
  </details>
}
