import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import './index.css'

try {
  const appearance = localStorage.getItem('certalpha_appearance_v1')
  document.documentElement.dataset.theme = appearance === 'dark' ? 'dark' : 'light'
} catch { document.documentElement.dataset.theme = 'light' }

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
