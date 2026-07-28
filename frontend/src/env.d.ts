/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_DATA_MODE?: 'mock' | 'chain'
  readonly VITE_RPC_URL?: string
  readonly VITE_API_URL?: string
  readonly VITE_DEPLOYMENT_JSON?: string
  readonly VITE_CC_ADDRESS?: string
  readonly VITE_MARKETPLACE_ADDRESS?: string
  readonly VITE_CREDIT_ADDRESS?: string
  readonly VITE_AGENT_ADDRESSES?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
