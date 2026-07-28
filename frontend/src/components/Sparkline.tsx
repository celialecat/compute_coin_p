import { useMemo } from 'react'

import { formatCc } from '../lib/format'

export function Sparkline({ values }: { values: bigint[] }) {
  const width = 640
  const height = 160
  const padding = 16

  const path = useMemo(() => {
    if (values.length === 0) {
      return ''
    }
    const numeric = values.map((value) => Number(value / 10n ** 18n))
    const min = Math.min(...numeric)
    const max = Math.max(...numeric)
    const range = max - min || 1
    return numeric
      .map((value, index) => {
        const x = padding + (index / Math.max(1, numeric.length - 1)) * (width - padding * 2)
        const y = height - padding - ((value - min) / range) * (height - padding * 2)
        return `${index === 0 ? 'M' : 'L'} ${x} ${y}`
      })
      .join(' ')
  }, [values])

  const latest = values.at(-1) ?? 0n
  return (
    <div className="rounded-2xl border border-white/10 bg-slate-950/50 p-4 shadow-glow">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <p className="text-xs uppercase tracking-[0.3em] text-sky-300/70">Supply trend</p>
          <p className="text-sm text-slate-300">Mock stream updates supply and burn pressure over time.</p>
        </div>
        <div className="text-right font-mono text-xs text-slate-400">
          <div>Latest</div>
          <div className="text-slate-100">{formatCc(latest)} CC</div>
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-40 w-full">
        <defs>
          <linearGradient id="supplyStroke" x1="0%" x2="100%" y1="0%" y2="0%">
            <stop offset="0%" stopColor="#38bdf8" />
            <stop offset="100%" stopColor="#818cf8" />
          </linearGradient>
          <linearGradient id="supplyFill" x1="0%" x2="0%" y1="0%" y2="100%">
            <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.35" />
            <stop offset="100%" stopColor="#38bdf8" stopOpacity="0" />
          </linearGradient>
        </defs>
        <path
          d={`${path} L ${width - padding} ${height - padding} L ${padding} ${height - padding} Z`}
          fill="url(#supplyFill)"
        />
        <path d={path} fill="none" stroke="url(#supplyStroke)" strokeWidth="3" strokeLinecap="round" />
      </svg>
    </div>
  )
}
