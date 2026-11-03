import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
const server = await createServer({ server: { middlewareMode: true }, appType: 'custom' })
try {
  const { AssistantAnswer } = await server.ssrLoadModule('/src/components/AssistantAnswer.tsx')
  const render = props => renderToStaticMarkup(createElement(AssistantAnswer, props))
  const long = '背景文字'.repeat(300) + '末尾限制：不允许正式推理'
  const html = render({ text: '# 结果\n\n' + long + '\n\n## 回测尚未执行\n\n目标 Sharpe：1.5\n\n示例年化收益：20%', question: '为什么未通过' })
  assert.ok(html.includes('末尾限制：不允许正式推理'))
  assert.ok(html.includes(long))
  assert.ok(html.includes('问题诊断'))
  assert.ok(!html.includes('answer-metric'))
  assert.ok(!html.includes('可验证、可追溯'))
  assert.ok(!html.includes('AI 研究提案'))
  assert.ok(!html.includes('text-ok'))
  const sources = [{ n: 1, title: '来源甲', url: 'https://example.com/a', excerpt: '原文摘录', pdf_verified: true }]
  const cited = render({ text: '主张 [1]。未绑定编号 [2]。', sources })
  assert.ok(cited.includes('[1] 查看引用来源'))
  assert.ok(!cited.includes('[2] 查看引用来源'))
  assert.ok(cited.includes('原文摘录'))
  assert.ok(cited.includes('不代表其支持当前主张'))
  assert.ok(!render({ text: '目标 Sharpe：1.5' }).includes('先看结论'))
  assert.ok(!render({ text: '[恶意](javascript:alert)' }).includes('href="javascript:'))
  console.log('PASS rendered long content, neutral evidence, no prose metric cards, expandable bound citations')
} finally { await server.close() }
