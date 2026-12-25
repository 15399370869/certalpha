import { getDocument, GlobalWorkerOptions } from 'pdfjs-dist/legacy/build/pdf.mjs'
import { characterCount, takeText } from './attachmentText'
import workerUrl from 'pdfjs-dist/legacy/build/pdf.worker.min.mjs?worker&url'

// Vite emits a .js module so the workspace server serves the correct worker MIME.
GlobalWorkerOptions.workerSrc = workerUrl
const cMaps = import.meta.env.DEV ? '/node_modules/pdfjs-dist/cmaps/' : '/assets/pdfjs/cmaps/'

export async function readPdfAttachment(file: File, limit: number, signal: AbortSignal,
  progress: (page: number, total: number) => void) {
  if (file.size > 64 * 1024 * 1024) throw new Error('PDF 超过 64 MB，请拆分或压缩后重试。')
  const data = new Uint8Array(await file.arrayBuffer())
  signal.throwIfAborted()
  if (!new TextDecoder().decode(data.subarray(0, 1024)).includes('%PDF-')) {
    throw new Error('文件没有有效的 PDF 标识，请检查文件格式或重新下载。')
  }
  const task = getDocument({
    data, cMapUrl: new URL(cMaps, location.origin).href, cMapPacked: true,
    useWorkerFetch: true, useWasm: false, useSystemFonts: true,
  })
  const cancel = () => { void task.destroy().catch(() => {}) }
  signal.addEventListener('abort', cancel, { once: true })
  try {
    const pdf = await task.promise
    let text = ''
    let originalChars = 0
    let emptyPages = 0
    for (let n = 1; n <= pdf.numPages; n++) {
      signal.throwIfAborted()
      progress(n, pdf.numPages)
      const page = await pdf.getPage(n)
      const { items } = await page.getTextContent()
      const body = items.map(item => 'str' in item ? item.str + (item.hasEOL ? '\n' : '') : '')
        .join('').replace(/\p{Cc}/gu, ch => ch === '\n' || ch === '\t' ? ch : '').trim()
      page.cleanup()
      if (!body) { emptyPages++; continue }
      const section = (originalChars ? '\n\n' : '') + '【PDF 第 ' + n + ' 页】\n' + body
      if (originalChars < limit) text += takeText(section, limit - originalChars)
      originalChars += characterCount(section)
      if (originalChars > 10_000_000) throw new Error('PDF 提取文字超过接口上限，请分拆文件。')
    }
    if (!text) throw new Error('PDF 未提取到文字。若是扫描件，请先进行 OCR 文字识别。')
    return { text, originalChars, emptyPages }
  } catch (error) {
    if (error instanceof Error && error.name === 'PasswordException') {
      throw new Error('PDF 已加密，请解锁后重新添加。')
    }
    if (error instanceof Error && error.message.startsWith('PDF ')) throw error
    throw new Error('PDF 读取失败，请确认文件完整、可打开，或刷新页面后重试。')
  } finally {
    signal.removeEventListener('abort', cancel)
    await task.destroy().catch(() => {})
  }
}
