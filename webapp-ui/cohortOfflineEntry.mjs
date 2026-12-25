import {createElement} from 'react'
import {createRoot} from 'react-dom/client'
import './src/pages/autoresearch.css'
import {CohortResults} from './src/pages/CohortResearch.tsx'

const data = JSON.parse(document.getElementById('study-data').textContent)
if (data.state !== 'done' || !data.verified) throw Error('研究记录未通过核验')
document.getElementById('study-name').textContent = data.id
createRoot(document.getElementById('study')).render(createElement(CohortResults, {data}))
