export const WAD = 10n ** 18n

export function formatCc(value: bigint | number | string): string {
  const raw = typeof value === 'bigint' ? value : BigInt(value)
  const sign = raw < 0n ? '-' : ''
  const abs = raw < 0n ? -raw : raw
  const whole = abs / WAD
  const fraction = abs % WAD
  if (fraction === 0n) {
    return `${sign}${whole.toString()}`
  }
  const fractionString = fraction.toString().padStart(18, '0').replace(/0+$/, '')
  return `${sign}${whole.toString()}.${fractionString}`
}

export function formatPercent(ratio: number): string {
  return `${(ratio * 100).toFixed(1)}%`
}

export function formatCompactWei(value: bigint | number | string): string {
  return `${formatCc(value)} CC`
}

export function truncateAddress(address: string): string {
  if (address.length <= 12) {
    return address
  }
  return `${address.slice(0, 6)}…${address.slice(-4)}`
}
