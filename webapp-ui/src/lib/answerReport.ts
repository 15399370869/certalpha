import { parseMarkdown } from './answerMarkdown'
import type { Block } from './answerMarkdown'
import { answerKind, citationSource } from './answerPresentation'
import type { AnswerSource } from './answerPresentation'

export function unresolvedCitations(text: string, sources: AnswerSource[]): number[] {
  const found = new Set<number>()
  function visit(blocks: Block[]) {
    for (const block of blocks) {
      if (block.kind === 'code' || block.kind === 'formula') continue
      if (block.kind === 'quote') { visit(block.blocks); continue }
      const texts = block.kind === 'table' ? [...block.headers, ...block.rows.flat()] : block.kind === 'list' ? block.items : [block.text]
      for (const value of texts) {
        const plain = value.replace(/`[^`]*`/g, '').replace(/\$[^$\n]*\$/g, '')
          .replace(/\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]/g, '')
        for (const match of plain.matchAll(/(?<!!)\[(\d+)\](?!\()/g)) {
          const n = Number(match[1]); if (!citationSource(n, sources)) found.add(n)
        }
      }
    }
  }
  visit(parseMarkdown(text))
  return [...found].sort((a, b) => a - b)
}

export function answerReport(text: string, question: string, sources: AnswerSource[], exportedAt: string,
  metadata: { model?: string; replied_at?: string } = {}) {
  return { schema: 'chat-answer-report/v1', exported_at_utc: exportedAt, question,
    recorded_model: metadata.model || null, reply_timestamp: metadata.replied_at || null,
    answer_kind: answerKind(question), answer_text: text, sources,
    unresolved_citations: unresolvedCitations(text, sources),
    claim_support_status: 'NOT_REVIEWED',
    boundary: '来源文件校验不等于主张得到支持；对话中的数字保留其原有口径，不自动转为实测结果或正式资格。' }
}

export function answerReportMarkdown(report: ReturnType<typeof answerReport>): string {
  const lines = ['# 对话回答与来源记录', '', `回答类型：${report.answer_kind}`, '', `导出时间：${report.exported_at_utc}`, '']
  lines.push('原回复模型记录：' + (report.recorded_model || '未保存'), '', '原回复时间：' + (report.reply_timestamp || '未保存'), '')
  if (report.question) lines.push('## 本轮问题', '', report.question, '')
  lines.push('## 完整回答', '', report.answer_text, '', '## 来源记录与适用边界', '', report.boundary, '')
  if (report.unresolved_citations.length) lines.push('未匹配到唯一来源的编号：' + report.unresolved_citations.map(n => `[${n}]`).join('、'), '')
  for (const source of report.sources) {
    lines.push(`### [${source.n}] ${source.title || '未命名来源'}`, '', source.url, '', source.excerpt || '没有可核验摘录。', '',
      source.pdf_verified ? 'PDF 文件已校验。' : source.web_read ? '已在线读取正文节选。' : source.abstract_only ? '仅取得摘要。' : '来源待核验。', '')
    if (source.web_url) lines.push('在线正文链接 ' + source.web_url, '')
    if (source.evidence_level) lines.push('记录等级：' + source.evidence_level, '')
    if (source.pdf_sha256) lines.push('PDF SHA256：' + source.pdf_sha256, '')
    if (source.paper_id) lines.push('论文标识：' + source.paper_id, '')
  }
  if (!report.sources.length) lines.push('本轮没有绑定可回读的来源记录。')
  return lines.join('\n')
}
