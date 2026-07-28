import { useMemo, useState } from 'react'

import { AdminView } from './components/AdminView'
import { ProviderView } from './components/ProviderView'
import { MetricCard } from './components/MetricCard'
import { useProtocol } from './protocol'
import { formatCc, truncateAddress } from './lib/format'

type Tab = 'admin' | 'provider'

function Badge({ children, tone }: { children: string; tone: 'sky' | 'emerald' | 'amber' | 'rose' | 'violet' }) {
  const tones = {
    sky: 'border-sky-400/30 bg-sky-400/10 text-sky-200',
    emerald: 'border-emerald-400/30 bg-emerald-400/10 text-emerald-200',
    amber: 'border-amber-400/30 bg-amber-400/10 text-amber-100',
    rose: 'border-rose-400/30 bg-rose-400/10 text-rose-200',
    violet: 'border-violet-400/30 bg-violet-400/10 text-violet-200',
  } as const
  return <span className={`rounded-full border px-3 py-1 text-xs font-semibold uppercase tracking-[0.24em] ${tones[tone]}`}>{children}</span>
}

function Toast({ message }: { message: string | null }) {
  if (!message) {
    return null
  }
  return (
    <div className="fixed bottom-4 right-4 z-50 rounded-2xl border border-emerald-400/30 bg-slate-950 px-4 py-3 text-sm text-emerald-100 shadow-glow">
      {message}
    </div>
  )
}

function App() {
  const protocol = useProtocol()
  const [tab, setTab] = useState<Tab>('admin')
  const [toast, setToast] = useState<string | null>(null)

  const activeTone = useMemo(() => {
    if (protocol.mode === 'mock') {
      return 'violet' as const
    }
    if (protocol.connectionStatus === 'connected') {
      return 'emerald' as const
    }
    if (protocol.connectionStatus === 'connecting') {
      return 'amber' as const
    }
    return 'rose' as const
  }, [protocol.connectionStatus, protocol.mode])

  const showToast = (message: string) => {
    setToast(message)
    window.setTimeout(() => setToast(null), 2500)
  }

  const handlePause = async () => {
    await protocol.togglePause()
    showToast(protocol.paused ? 'Protocol resumed' : 'Protocol paused')
  }

  const handleConnect = async () => {
    await protocol.connectWallet()
    showToast('Wallet connected')
  }

  return (
    <div className="min-h-screen bg-[radial-gradient(circle_at_top,_rgba(56,189,248,0.16),_transparent_36%),linear-gradient(180deg,_#020617_0%,_#020617_100%)] text-slate-100">
      <header className="border-b border-white/10 bg-slate-950/60 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-col gap-4 px-4 py-4 lg:flex-row lg:items-center lg:justify-between lg:px-6">
          <div>
            <p className="text-xs uppercase tracking-[0.36em] text-sky-300/70">ComputeCoin</p>
            <h1 className="mt-1 text-2xl font-semibold tracking-tight text-slate-50 md:text-3xl">Central Bank & GPU Market Dashboard</h1>
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <Badge tone={activeTone}>{protocol.mode}</Badge>
              <Badge tone={protocol.connectionStatus === 'connected' ? 'emerald' : protocol.connectionStatus === 'connecting' ? 'amber' : protocol.connectionStatus === 'error' ? 'rose' : 'violet'}>
                {protocol.connectionLabel}
              </Badge>
              {protocol.paused ? <Badge tone="rose">Paused</Badge> : <Badge tone="emerald">Live</Badge>}
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-[1fr_auto_auto] xl:items-center">
            <div className="rounded-2xl border border-white/10 bg-slate-900/80 px-4 py-3">
              <div className="text-xs uppercase tracking-[0.24em] text-slate-400">Connected wallet</div>
              <div className="mt-1 font-mono text-sm text-slate-100">{protocol.walletAddress ? truncateAddress(protocol.walletAddress) : 'Not connected'}</div>
            </div>
            <div className="rounded-2xl border border-white/10 bg-slate-900/80 px-4 py-3">
              <div className="text-xs uppercase tracking-[0.24em] text-slate-400">CC balance</div>
              <div className="mt-1 font-mono text-sm text-slate-100">{formatCc(protocol.ccBalance)} CC</div>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                className="rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950 transition hover:bg-sky-400"
                onClick={() => void handleConnect()}
              >
                Connect Wallet
              </button>
              <button
                type="button"
                className={`rounded-xl px-4 py-2 font-semibold transition ${protocol.paused ? 'bg-rose-500 text-white hover:bg-rose-400' : 'bg-amber-400 text-slate-950 hover:bg-amber-300'}`}
                onClick={() => void handlePause()}
              >
                {protocol.paused ? 'Unpause' : 'Emergency Pause'}
              </button>
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl px-4 py-6 lg:px-6">
        <section className="mb-6 grid gap-4 md:grid-cols-3">
          <MetricCard label="Mode" value={protocol.mode === 'mock' ? 'Mock data' : 'Chain + backend'} />
          <MetricCard label="Connection" value={protocol.connectionLabel} />
          <MetricCard label="Conversion rate" value={`1 CC = $${protocol.conversionRateUsd.toFixed(2)}`} />
        </section>

        <div className="mb-6 flex flex-wrap gap-2 rounded-2xl border border-white/10 bg-slate-950/60 p-2 shadow-glow">
          <button
            type="button"
            className={`rounded-xl px-4 py-2 font-semibold transition ${tab === 'admin' ? 'bg-sky-500 text-slate-950' : 'text-slate-300 hover:bg-white/5'}`}
            onClick={() => setTab('admin')}
          >
            Central Bank / Admin View
          </button>
          <button
            type="button"
            className={`rounded-xl px-4 py-2 font-semibold transition ${tab === 'provider' ? 'bg-sky-500 text-slate-950' : 'text-slate-300 hover:bg-white/5'}`}
            onClick={() => setTab('provider')}
          >
            GPU Provider View
          </button>
        </div>

        {tab === 'admin' ? (
          <AdminView macro={protocol.macro} agents={protocol.agents} supplyHistory={protocol.supplyHistory} paused={protocol.paused} />
        ) : (
          <ProviderView
            walletAddress={protocol.walletAddress}
            ccBalance={protocol.ccBalance}
            earningsBase={protocol.providerEarnings.base}
            earningsSubsidy={protocol.providerEarnings.subsidy}
            listings={protocol.listings}
            rentals={protocol.rentals}
            onListGpu={protocol.listGpu}
            onConfirmRental={protocol.confirmRental}
            onWithdraw={(amount) => {
              protocol.withdrawFiat(amount)
              showToast(`Withdrew ${formatCc(amount)} CC`)
            }}
          />
        )}
      </main>

      <Toast message={toast} />
    </div>
  )
}

export default App
