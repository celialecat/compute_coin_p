import { formatCc } from '../lib/format'

export function MetricCard({
  label,
  value,
  accent,
}: {
  label: string
  value: bigint | number | string
  accent?: string
}) {
  return (
    <article className="rounded-2xl border border-white/10 bg-slate-950/60 p-4 shadow-glow">
      <p className="text-xs uppercase tracking-[0.28em] text-slate-400">{label}</p>
      <div className={`mt-3 font-mono text-2xl font-semibold ${accent ?? 'text-slate-50'}`}>
        {typeof value === 'string'
          ? value
          : typeof value === 'number'
            ? value.toLocaleString()
            : `${formatCc(value)} CC`}
      </div>
    </article>
  )
}
