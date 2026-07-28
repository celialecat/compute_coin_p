import { Sparkline } from './Sparkline'
import { AgentsTable } from './AgentsTable'
import { MetricCard } from './MetricCard'
import { formatPercent } from '../lib/format'
import type { AgentRow, MacroMetrics } from '../protocol'

export function AdminView({ macro, agents, supplyHistory, paused }: { macro: MacroMetrics; agents: AgentRow[]; supplyHistory: bigint[]; paused: boolean }) {
  return (
    <div className="space-y-6">
      {paused ? (
        <div className="rounded-2xl border border-amber-400/30 bg-amber-400/10 px-4 py-3 text-amber-100">
          PAUSED — protocol activity is administratively halted.
        </div>
      ) : null}

      <section className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="Total CC Minted" value={macro.totalMinted} accent="text-sky-300" />
        <MetricCard label="Total Burned" value={macro.totalBurned} accent="text-rose-300" />
        <MetricCard label="Circulating Supply" value={macro.totalSupply} accent="text-emerald-300" />
        <MetricCard label="Total Subsidy Minted" value={macro.totalSubsidyMinted} accent="text-violet-300" />
        <MetricCard label="Total Agents" value={macro.totalAgents} />
        <MetricCard label="Total Liquidations" value={macro.totalLiquidations} />
        <MetricCard label="Systemic Default Rate" value={formatPercent(macro.defaultRate)} accent="text-orange-300" />
        <MetricCard label="Total Debt" value={macro.totalDebt} accent="text-cyan-300" />
      </section>

      <Sparkline values={supplyHistory} />
      <AgentsTable agents={agents} />
    </div>
  )
}
