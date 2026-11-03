// 来源链接 — 把 kb_docs/citations 渲染为可点击链接
// 支持 "标题 | https://…" 格式(网络爬取来源)与纯文本(本地兜底)
import { ExternalLink, FileText } from 'lucide-react'

function parseSource(s: string): { title: string; url?: string } | null {
  const m = String(s ?? '').match(/^(.*?)\|\s*(https?:\/\/\S+)$/)
  if (m && m[2]) return { title: (m[1] || m[2]).trim(), url: m[2] }
  if (/^https?:\/\//.test(s)) return { title: s, url: s }
  return s ? { title: s } : null
}

export function SourceLinks({ sources, compact = false }: {
  sources?: string[] | null
  compact?: boolean
}) {
  const items = (sources ?? []).map(parseSource).filter((x): x is NonNullable<typeof x> => x != null)
  if (items.length === 0) return null
  return (
    <div className={`space-y-1 ${compact ? '' : 'mt-2'}`}>
      {items.map((it, i) => (
        it.url ? (
          <a key={i} href={it.url} target="_blank" rel="noreferrer"
            className="flex items-start gap-1.5 text-[11px] leading-snug text-brand underline-offset-2 hover:underline"
            title={it.url}>
            <ExternalLink size={11} className="mt-0.5 shrink-0" aria-hidden />
            <span className="break-all">{it.title}</span>
          </a>
        ) : (
          <span key={i} className="flex items-start gap-1.5 text-[11px] leading-snug text-muted" title="本地知识库检索线索（未核验）">
            <FileText size={11} className="mt-0.5 shrink-0" aria-hidden />
            <span className="break-all">{it.title}</span>
          </span>
        )
      ))}
    </div>
  )
}
