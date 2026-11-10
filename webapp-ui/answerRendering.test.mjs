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
  const { answerText } = await server.ssrLoadModule('/src/lib/answerText.ts')
  const { parseMarkdown, splitCells } = await server.ssrLoadModule('/src/lib/answerMarkdown.ts')
  const broken = String.raw`{"action":"reply","text":"## 可证伪假设\n\n变量 \(F_t^o\)\n\n\[\bar{C}=\frac{a}{b}\]"}`
  const recovered = answerText(broken)
  const { conversationText } = await server.ssrLoadModule('/src/components/ChatActions.tsx')
  assert.equal(conversationText([{ role: 'assistant', text: broken }]), `AI：\n${recovered.text}`)
  assert.equal(conversationText([{ role: 'user', text: broken }]), `我：\n${broken}`)
  assert.equal(recovered.text, '## 可证伪假设\n\n变量 \\(F_t^o\\)\n\n\\[\\bar{C}=\\frac{a}{b}\\]')
  const recoveredHtml = render({ text: broken })
  assert.ok(recoveredHtml.includes('可证伪假设') && recoveredHtml.includes('katex'))
  assert.ok(!recoveredHtml.includes('&quot;action&quot;'))
  assert.ok(!recoveredHtml.includes('katex-error'))
  const literal = String.raw`C:\new\test 的代码字符串 \n 不应再解码`
  assert.equal(answerText(JSON.stringify({ action: 'reply', text: literal })).text, literal)
  for (const raw of [
    '{"action":"search_papers","query":"Jegadeesh 1990","max":5"}',
    '{"action":"reply","text":"one","text":"two"}',
    '{"action":"reply","text":"cut off',
    '{"action":"mine_factor","text":"must not display as answer"}',
  ]) {
    assert.ok(answerText(raw).text.includes('未能形成'))
    assert.ok(!render({ text: raw }).includes('&quot;action&quot;'))
  }
  assert.equal(answerText('普通说明').text, '普通说明')
  const ordinary = render({ text: 'Value, Growth, Momentum, Quality, Size, Liquidity\nIR=4.35；CSI1000；rank(close)；alpha_beta' })
  assert.ok(!ordinary.includes('class="katex'))
  assert.ok(ordinary.includes('alpha_beta') && ordinary.includes('Value, Growth'))
  const table = String.raw`| 名称 | 条件 | 表达式 |
| --- | --- | --- |
| 阈值 | $|IC| \ge 0.02$ | \(a \| b\) |
| 字符 | a\|b | ` + '`a|b` |'
  assert.equal(parseMarkdown(table)[0].rows.length, 2)
  assert.deepEqual(splitCells(String.raw`| x | a\|b | ` + '`a|b` |'), ['x', 'a|b', '`a|b`'])
  const tableHtml = render({ text: table })
  assert.equal((tableHtml.match(/<td>/g) || []).length, 6)
  assert.ok(tableHtml.includes('a|b'))
  const multiline = render({ text: String.raw`\[
\frac{a}{b}
\]

> **假设 H1**：未来收益差为正。

## 数据
保留末尾。` })
  assert.ok(multiline.includes('katex-display') && multiline.includes('<blockquote'))
  assert.ok(multiline.includes('保留末尾'))
  const unclosed = render({ text: '\\[x\n\n## 下一节\n仍然保留' })
  assert.ok(unclosed.includes('下一节') && unclosed.includes('仍然保留'))
  const invalidMath = render({ text: '$\\unknowncommand{x}$' })
  assert.ok(invalidMath.includes('answer-math-fallback') && invalidMath.includes('unknowncommand'))
  assert.ok(!render({ text: '<script>alert(1)</script>' }).includes('<script>'))
  assert.ok(!render({ text: '$\\href{javascript:alert(1)}{x}$' }).includes('href="javascript:'))
  const code = render({ text: '```json\n{"action":"reply","text":"example"}\n```\n\n代码说明' })
  assert.ok(code.includes('answer-code') && code.includes('代码说明'))
  console.log('PASS reply recovery, malformed protocol guard, literal prose, math/table boundaries, quotes, safe fallback')
  console.log('PASS rendered long content, neutral evidence, no prose metric cards, expandable bound citations')
} finally { await server.close() }
