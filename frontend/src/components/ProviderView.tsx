import { useMemo, useState } from 'react'

import { DEFAULT_CURRENCY_RATE, DEFAULT_GPU_MODELS } from '../lib/constants'
import { formatCc, truncateAddress } from '../lib/format'
import type { Listing, Rental } from '../protocol'

export function ProviderView({
  walletAddress,
  ccBalance,
  earningsBase,
  earningsSubsidy,
  listings,
  rentals,
  onListGpu,
  onConfirmRental,
  onWithdraw,
}: {
  walletAddress: string
  ccBalance: bigint
  earningsBase: bigint
  earningsSubsidy: bigint
  listings: Listing[]
  rentals: Rental[]
  onListGpu: (hardwareType: string, pricePerHourCc: bigint) => void
  onConfirmRental: (rentalId: number) => void
  onWithdraw: (amount: bigint) => void
}) {
  const [hardwareType, setHardwareType] = useState<(typeof DEFAULT_GPU_MODELS)[number]>(DEFAULT_GPU_MODELS[0])
  const [pricePerHour, setPricePerHour] = useState('250')
  const [withdrawAmount, setWithdrawAmount] = useState('0')

  const totalEarnings = useMemo(() => earningsBase + earningsSubsidy, [earningsBase, earningsSubsidy])
  const parseCcToWei = (value: string): bigint => {
    const normalized = value.trim()
    if (normalized.length === 0) {
      return 0n
    }
    const cc = Number.parseInt(normalized, 10)
    return BigInt(Number.isNaN(cc) || cc < 0 ? 0 : cc) * 10n ** 18n
  }
  const priceWei = parseCcToWei(pricePerHour)
  const withdrawWei = parseCcToWei(withdrawAmount)

  return (
    <div className="grid gap-6 xl:grid-cols-[1.3fr_0.9fr]">
      <section className="space-y-6">
        <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-5 shadow-glow">
          <p className="text-xs uppercase tracking-[0.3em] text-slate-400">Wallet</p>
          <div className="mt-2 flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="font-mono text-lg text-slate-100">{truncateAddress(walletAddress)}</div>
              <div className="mt-1 text-sm text-slate-400">Provider balance: {formatCc(ccBalance)} CC</div>
            </div>
            <div className="rounded-full border border-sky-400/30 bg-sky-400/10 px-3 py-1 text-xs font-semibold uppercase tracking-[0.25em] text-sky-200">
              CC balance visible
            </div>
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-4">
            <p className="text-xs uppercase tracking-[0.28em] text-slate-400">Base earnings</p>
            <div className="mt-2 font-mono text-2xl text-slate-50">{formatCc(earningsBase)} CC</div>
          </div>
          <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-4">
            <p className="text-xs uppercase tracking-[0.28em] text-slate-400">Minted subsidy bonus</p>
            <div className="mt-2 font-mono text-2xl text-slate-50">{formatCc(earningsSubsidy)} CC</div>
          </div>
          <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-4">
            <p className="text-xs uppercase tracking-[0.28em] text-slate-400">Total earnings</p>
            <div className="mt-2 font-mono text-2xl text-emerald-300">{formatCc(totalEarnings)} CC</div>
          </div>
        </div>

        <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-5 shadow-glow">
          <div className="flex items-center justify-between gap-4">
            <div>
              <p className="text-xs uppercase tracking-[0.3em] text-slate-400">List compute</p>
              <p className="text-sm text-slate-300">Publish GPU capacity with a subsidized hourly price.</p>
            </div>
            <div className="rounded-full bg-violet-500/10 px-3 py-1 text-xs uppercase tracking-[0.24em] text-violet-200">
              Active listings {listings.length}
            </div>
          </div>
          <div className="mt-4 grid gap-3 md:grid-cols-[1fr_1fr_auto]">
            <label className="space-y-2">
              <span className="text-xs uppercase tracking-[0.2em] text-slate-400">Hardware</span>
              <select
                className="w-full rounded-xl border border-white/10 bg-slate-900 px-3 py-2 text-slate-100 outline-none ring-0 focus:border-sky-400"
                value={hardwareType}
                onChange={(event) => setHardwareType(event.target.value as (typeof DEFAULT_GPU_MODELS)[number])}
              >
                {DEFAULT_GPU_MODELS.map((model) => (
                  <option key={model} value={model}>
                    {model}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-2">
              <span className="text-xs uppercase tracking-[0.2em] text-slate-400">Price / hour (CC)</span>
              <input
                type="number"
                min="0"
                step="1"
                className="w-full rounded-xl border border-white/10 bg-slate-900 px-3 py-2 text-slate-100 outline-none focus:border-sky-400"
                value={pricePerHour}
                onChange={(event) => setPricePerHour(event.target.value)}
              />
            </label>
            <button
              type="button"
              className="self-end rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950 transition hover:bg-sky-400"
              onClick={() => onListGpu(hardwareType, priceWei)}
            >
              Add listing
            </button>
          </div>
        </div>

        <div className="overflow-hidden rounded-2xl border border-white/10 bg-slate-950/60 shadow-glow">
          <div className="border-b border-white/10 px-4 py-3">
            <p className="text-xs uppercase tracking-[0.3em] text-slate-400">Listings</p>
          </div>
          <div className="divide-y divide-white/5">
            {listings.map((listing) => (
              <div key={listing.id} className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
                <div>
                  <div className="font-medium text-slate-100">{listing.hardwareType}</div>
                  <div className="text-xs font-mono text-slate-400">{truncateAddress(listing.provider)}</div>
                </div>
                <div className="text-right font-mono text-slate-200">{formatCc(listing.pricePerHourCc)} CC / hour</div>
                <span className={`rounded-full px-3 py-1 text-xs uppercase tracking-[0.2em] ${listing.active ? 'bg-emerald-500/10 text-emerald-300' : 'bg-slate-500/10 text-slate-300'}`}>
                  {listing.active ? 'active' : 'inactive'}
                </span>
              </div>
            ))}
            {listings.length === 0 ? <div className="px-4 py-8 text-slate-400">No listings yet.</div> : null}
          </div>
        </div>
      </section>

      <aside className="space-y-6">
        <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-5 shadow-glow">
          <p className="text-xs uppercase tracking-[0.3em] text-slate-400">Withdraw / Convert to Fiat</p>
          <div className="mt-4 rounded-2xl border border-white/10 bg-slate-900/70 p-4">
            <div className="flex items-center justify-between text-sm text-slate-300">
              <span>CC balance</span>
              <span className="font-mono">{formatCc(ccBalance)} CC</span>
            </div>
            <div className="mt-2 flex items-center justify-between text-sm text-slate-300">
              <span>Mock conversion rate</span>
              <span className="font-mono">1 CC = ${DEFAULT_CURRENCY_RATE.toFixed(2)}</span>
            </div>
          </div>
          <label className="mt-4 block space-y-2">
            <span className="text-xs uppercase tracking-[0.2em] text-slate-400">Withdraw amount (CC)</span>
            <input
              type="number"
              min="0"
              step="1"
              className="w-full rounded-xl border border-white/10 bg-slate-900 px-3 py-2 text-slate-100 outline-none focus:border-sky-400"
              value={withdrawAmount}
              onChange={(event) => setWithdrawAmount(event.target.value)}
            />
          </label>
          <button
            type="button"
            className="mt-4 w-full rounded-xl bg-emerald-400 px-4 py-2 font-semibold text-slate-950 transition hover:bg-emerald-300"
            onClick={() => onWithdraw(withdrawWei)}
          >
            Withdraw
          </button>
        </div>

        <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-5 shadow-glow">
          <p className="text-xs uppercase tracking-[0.3em] text-slate-400">Rentals</p>
          <div className="mt-4 space-y-3">
            {rentals.map((rental) => (
              <div key={rental.id} className="rounded-2xl border border-white/10 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <div className="font-medium text-slate-100">Rental #{rental.id}</div>
                    <div className="text-xs font-mono text-slate-400">{truncateAddress(rental.agent)}</div>
                  </div>
                  <span className={`rounded-full px-3 py-1 text-xs uppercase tracking-[0.2em] ${rental.status === 'completed' ? 'bg-emerald-500/10 text-emerald-300' : rental.status === 'cancelled' ? 'bg-rose-500/10 text-rose-300' : 'bg-amber-500/10 text-amber-200'}`}>
                    {rental.status}
                  </span>
                </div>
                <div className="mt-3 grid grid-cols-2 gap-2 text-sm text-slate-300">
                  <div>Base: <span className="font-mono">{formatCc(rental.basePrice)} CC</span></div>
                  <div>Subsidy: <span className="font-mono">{formatCc(rental.subsidy)} CC</span></div>
                </div>
                {rental.status === 'active' ? (
                  <button
                    type="button"
                    className="mt-4 rounded-xl bg-violet-500 px-3 py-2 text-sm font-semibold text-white transition hover:bg-violet-400"
                    onClick={() => onConfirmRental(rental.id)}
                  >
                    Confirm completion
                  </button>
                ) : null}
              </div>
            ))}
            {rentals.length === 0 ? <div className="text-sm text-slate-400">No rentals yet.</div> : null}
          </div>
        </div>
      </aside>
    </div>
  )
}
