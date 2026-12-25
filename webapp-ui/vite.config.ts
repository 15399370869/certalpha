import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { readdirSync, readFileSync } from 'node:fs'
import { defineConfig } from 'vite'

// 开发模式: npm run dev (前端 5173, /api 代理到 Python 后端 8600)
// 交付模式: npm run build → dist 由 workspace_server.py 直接托管
export default defineConfig({
  plugins: [react(), tailwindcss(), {
    name: 'local-pdf-cmaps',
    apply: 'build',
    generateBundle() {
      // Some Chinese PDFs refer to predefined CMaps instead of embedding them.
      const pdf = new URL('./node_modules/pdfjs-dist/', import.meta.url)
      for (const name of ['LICENSE', ...readdirSync(new URL('cmaps/', pdf)).map(f => 'cmaps/' + f)]) {
        this.emitFile({ type: 'asset', fileName: 'assets/pdfjs/' + name, source: readFileSync(new URL(name, pdf)) })
      }
    },
  }],
  worker: { format: 'es' },
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8600',
    },
  },
})
