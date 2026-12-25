/** Export the existing read-only result view, with no server or network dependency. */
import {build} from 'vite'
import {spawnSync} from 'node:child_process'
import {existsSync, writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {createHash} from 'node:crypto'
import {resolve} from 'node:path'

const ui = fileURLToPath(new URL('.', import.meta.url))
const root = resolve(ui,'..')
const [id,out] = process.argv.slice(2)
if (!/^autoresearch_v2_cohort_[a-zA-Z0-9_-]{1,65}$/.test(id) || !out?.endsWith('.html'))
  throw Error('Usage: node exportCohortResearch.mjs <cohort id> <new .html path>')
if (existsSync(out)) throw Error('Output already exists')
const local = resolve(root, process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python')
const python = existsSync(local) ? local : 'python'
const read = spawnSync(python, ['-X','utf8','-c',
  'import json,sys; from certalpha.autoresearch_web import detail; print(json.dumps(detail(sys.argv[1]), ensure_ascii=False, allow_nan=False))',
  id], {cwd:root, encoding:'utf8', maxBuffer:64*1024*1024, windowsHide:true})
if (read.error) throw read.error
if (read.status !== 0) throw Error(read.stderr)
const data = JSON.parse(read.stdout)
if (data.id !== id || data.state !== 'done' || data.verified !== true || !data.comparison) throw Error('No verified study')
const output = await build({
  root:ui, configFile:false, publicDir:false, logLevel:'error',
  define:{'process.env.NODE_ENV': JSON.stringify('production')},
  build:{write:false, cssCodeSplit:false, minify:true,
    lib:{entry:resolve(ui,'cohortOfflineEntry.mjs'), name:'CertAlphaCohort', formats:['iife']}},
})
const items = [output].flat().flatMap(r=>r.output)
const js = items.filter(o=>o.type==='chunk')
const css = items.filter(o=>o.type==='asset' && o.fileName.endsWith('.css'))
if (js.length !== 1 || css.length !== 1) throw Error('Bundle must use exactly one script and stylesheet')
const code = js[0].code.replace(/<\/script/gi,'<\\/script').replace(/\r\n/g,'\n')
const hash = createHash('sha256').update(code).digest('base64')
const content = JSON.stringify(data).replace(/</g,'\\u003c')
const html = `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-${hash}'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CertAlpha · 跨股票样本检验</title>
<style>
:root{--color-bg:#f5f8f8;--color-ink:#152d3b;--color-panel:#fff;--color-brand:#06685e;--color-muted:#415d69;--color-line:#d8e4e5}
*{box-sizing:border-box}
body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:0;padding:clamp(10px,3vw,42px);background:var(--color-bg)}
body,button,select{font-family:system-ui,"Microsoft YaHei",sans-serif}
p,h1,h2,h3{margin:0}
summary{cursor:pointer} summary:hover{color:var(--color-brand)}
table{border-collapse:collapse}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #0e9189;outline-offset:2px}
header small{overflow-wrap:anywhere}header div{max-width:100%}
${css[0].source}
</style></head>
<body><main class="ar">
<header><div><h1>跨股票样本检验</h1><small id="study-name"></small></div>
<small>CertAlpha　·　离线只读　·　历史开发实验</small></header>
<section><h2>如何读这份对照</h2>
<p>在版本表中选择种子，查看候选及反例。开发期为 2019 至 2020 年。按证券代码模 17 分组，第 1、2、3 组用于开发，至少两组通过后每个机制只冻结一个代表。第 15、16 组在冻结后复核，后段为第 1 组 2022 年初至 2023 年 8 月 7 日。</p>
<p>六十日趋势与候选各占一半，前 20 只等权。次日开盘买入、第五日收盘卖出，买卖分别收取 3 和 13 bp。五日净增量以同家族五日根式为基准。历史通过不代表未来收益。</p></section>
<div id="study" class="cr"><noscript>请使用支持本地 JavaScript 的浏览器查看记录。</noscript></div>
</main><script id="study-data" type="application/json">${content}</script><script>${code}</script></body></html>`
writeFileSync(out, html, {flag:'wx', encoding:'utf8'})
console.log(id, data.summary.slots, 'proposals, offline export', Buffer.byteLength(html), 'bytes')
