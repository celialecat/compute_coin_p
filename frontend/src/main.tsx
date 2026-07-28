import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

import App from './App'
import './index.css'
import { ProtocolProvider } from './protocol'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ProtocolProvider>
      <App />
    </ProtocolProvider>
  </StrictMode>,
)
