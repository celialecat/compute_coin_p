import { formatCc, truncateAddress } from '../lib/format'
import type { AgentRow } from '../protocol'

export function AgentsTable({ agents }: { agents: AgentRow[] }) {
  return (
    <div className="overflow-hidden rounded-2xl border border-white/10 bg-slate-950/60 shadow-glow">
      <div className="border-b border-white/10 px-4 py-3">
        <p className="text-xs uppercase tracking-[0.3em] text-slate-400">Agents</p>
      </div>
      <div className="overflow-x-auto">
        <table className="min-w-full divide-y divide-white/10 text-left text-sm">
          <thead className="text-xs uppercase tracking-[0.24em] text-slate-400">
            <tr>
              <th className="px-4 py-3">Address</th>
              <th className="px-4 py-3">Collateral</th>
              <th className="px-4 py-3">Debt</th>
              <th className="px-4 py-3">Credit Limit</th>
              <th className="px-4 py-3">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/5">
            {agents.map((agent) => (
              <tr key={agent.address} className="text-slate-200">
                <td className="px-4 py-3 font-mono text-xs">{truncateAddress(agent.address)}</td>
                <td className="px-4 py-3 font-mono">{formatCc(agent.collateral)} CC</td>
                <td className="px-4 py-3 font-mono">{formatCc(agent.debt)} CC</td>
                <td className="px-4 py-3 font-mono">{formatCc(agent.creditLimit)} CC</td>
                <td className="px-4 py-3">
                  <span
                    className={`rounded-full px-2.5 py-1 text-xs font-semibold uppercase tracking-[0.2em] ${
                      agent.status === 'healthy'
                        ? 'bg-emerald-500/10 text-emerald-300'
                        : 'bg-rose-500/10 text-rose-300'
                    }`}
                  >
                    {agent.status}
                  </span>
                </td>
              </tr>
            ))}
            {agents.length === 0 ? (
              <tr>
                <td className="px-4 py-8 text-slate-400" colSpan={5}>
                  No agents available.
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
    </div>
  )
}
