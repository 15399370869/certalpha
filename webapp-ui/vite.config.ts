import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

// 开发模式: npm run dev (前端 5173, /api 代理到 Python 后端 8600)
// 交付模式: npm run build → dist 由 workspace_server.py 直接托管
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8600',
    },
  },
})
