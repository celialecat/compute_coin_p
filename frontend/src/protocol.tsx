/* eslint-disable react-refresh/only-export-components */
import { Contract, JsonRpcProvider, isAddress } from 'ethers'
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'

import { FALLBACK_AGENT_ADDRESSES, FALLBACK_ANVIL_ADDRESS } from './lib/constants'
import { WAD } from './lib/format'
import { computeCoinAbi } from './abis/computeCoin'

export type DataMode = 'mock' | 'chain'
export type ConnectionStatus = 'connected' | 'disconnected' | 'connecting' | 'error'

export type AgentStatus = 'healthy' | 'liquidated'

export type AgentRow = {
  address: string
  collateral: bigint
  debt: bigint
  creditLimit: bigint
  registered: boolean
  liquidated: boolean
  status: AgentStatus
}

export type Listing = {
  id: number
  provider: string
  hardwareType: string
  pricePerHourCc: bigint
  active: boolean
}

export type Rental = {
  id: number
  listingId: number
  provider: string
  agent: string
  hours: number
  basePrice: bigint
  subsidy: bigint
  status: 'active' | 'completed' | 'cancelled'
}

export type MacroMetrics = {
  totalMinted: bigint
  totalBurned: bigint
  totalSupply: bigint
  totalSubsidyMinted: bigint
  totalAgents: number
  totalLiquidations: number
  totalDebt: bigint
  defaultRate: number
}

type ProtocolContextValue = {
  mode: DataMode
  connectionStatus: ConnectionStatus
  walletAddress: string
  ccBalance: bigint
  paused: boolean
  agents: AgentRow[]
  listings: Listing[]
  rentals: Rental[]
  macro: MacroMetrics
  supplyHistory: bigint[]
  providerEarnings: { base: bigint; subsidy: bigint }
  conversionRateUsd: number
  connectWallet: () => Promise<void>
  togglePause: () => Promise<void>
  listGpu: (hardwareType: string, pricePerHourCc: bigint) => void
  confirmRental: (rentalId: number) => void
  withdrawFiat: (amount: bigint) => void
  refresh: () => Promise<void>
  connectionLabel: string
}

const ProtocolContext = createContext<ProtocolContextValue | null>(null)

function createMockWallet(index: number): string {
  const suffix = (index + 1).toString(16).padStart(40, '0')
  return `0x${suffix}`
}

function createInitialMockState() {
  const agentAddresses = FALLBACK_AGENT_ADDRESSES
  return {
    walletAddress: createMockWallet(0),
    ccBalance: 12_500n * WAD,
    paused: false,
    providerEarnings: { base: 0n, subsidy: 0n },
    listings: [
      {
        id: 0,
        provider: FALLBACK_ANVIL_ADDRESS,
        hardwareType: 'A100',
        pricePerHourCc: 420n * WAD,
        active: true,
      },
    ] as Listing[],
    rentals: [
      {
        id: 0,
        listingId: 0,
        provider: FALLBACK_ANVIL_ADDRESS,
        agent: agentAddresses[0],
        hours: 2,
        basePrice: 840n * WAD,
        subsidy: 120n * WAD,
        status: 'active' as const,
      },
    ] as Rental[],
    agents: [
      {
        address: agentAddresses[0],
        collateral: 2_000n * WAD,
        debt: 600n * WAD,
        creditLimit: 1_000n * WAD,
        registered: true,
        liquidated: false,
        status: 'healthy' as const,
      },
      {
        address: agentAddresses[1],
        collateral: 1_500n * WAD,
        debt: 0n,
        creditLimit: 750n * WAD,
        registered: true,
        liquidated: false,
        status: 'healthy' as const,
      },
      {
        address: agentAddresses[2],
        collateral: 500n * WAD,
        debt: 500n * WAD,
        creditLimit: 500n * WAD,
        registered: true,
        liquidated: false,
        status: 'healthy' as const,
      },
    ] as AgentRow[],
    macro: {
      totalMinted: 25_000n * WAD,
      totalBurned: 8_200n * WAD,
      totalSupply: 16_800n * WAD,
      totalSubsidyMinted: 600n * WAD,
      totalAgents: 3,
      totalLiquidations: 0,
      totalDebt: 1_100n * WAD,
      defaultRate: 0,
    } satisfies MacroMetrics,
    supplyHistory: [15_900n * WAD, 16_120n * WAD, 16_560n * WAD, 16_820n * WAD, 16_800n * WAD],
    conversionRateUsd: 3.25,
  }
}

type MockState = ReturnType<typeof createInitialMockState>

async function requestBrowserAccounts(): Promise<string[] | null> {
  const ethereum = (window as Window & { ethereum?: { request: (args: { method: string }) => Promise<string[]> } }).ethereum
  if (!ethereum) {
    return null
  }
  const accounts = await ethereum.request({ method: 'eth_requestAccounts' })
  return accounts
}

function createProvider(rpcUrl: string): JsonRpcProvider {
  return new JsonRpcProvider(rpcUrl, undefined, { staticNetwork: true })
}

export function ProtocolProvider({ children }: { children: ReactNode }) {
  const mode: DataMode = (import.meta.env.VITE_DATA_MODE ?? 'mock') === 'chain' ? 'chain' : 'mock'
  const initialMockState = mode === 'mock' ? createInitialMockState() : null
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>(mode === 'mock' ? 'connected' : 'disconnected')
  const [walletAddress, setWalletAddress] = useState(initialMockState?.walletAddress ?? '')
  const [ccBalance, setCcBalance] = useState(initialMockState?.ccBalance ?? 0n)
  const [paused, setPaused] = useState(initialMockState?.paused ?? false)
  const [listings, setListings] = useState<Listing[]>(initialMockState?.listings ?? [])
  const [rentals, setRentals] = useState<Rental[]>(initialMockState?.rentals ?? [])
  const [agents, setAgents] = useState<AgentRow[]>(initialMockState?.agents ?? [])
  const [macro, setMacro] = useState<MacroMetrics>(initialMockState?.macro ?? {
    totalMinted: 0n,
    totalBurned: 0n,
    totalSupply: 0n,
    totalSubsidyMinted: 0n,
    totalAgents: 0,
    totalLiquidations: 0,
    totalDebt: 0n,
    defaultRate: 0,
  })
  const [supplyHistory, setSupplyHistory] = useState<bigint[]>(initialMockState?.supplyHistory ?? [])
  const [providerEarnings, setProviderEarnings] = useState(initialMockState?.providerEarnings ?? { base: 0n, subsidy: 0n })
  const mockStateRef = useRef<MockState>(initialMockState ?? createInitialMockState())
  const providerRef = useRef<JsonRpcProvider | null>(null)
  const walletAddressRef = useRef(walletAddress)

  const agentAddresses = useMemo(() => {
    const fromEnv = import.meta.env.VITE_AGENT_ADDRESSES?.split(',').map((value) => value.trim()).filter(Boolean) ?? []
    return fromEnv.length > 0 ? fromEnv : FALLBACK_AGENT_ADDRESSES
  }, [])

  const apiUrl = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'
  const rpcUrl = import.meta.env.VITE_RPC_URL ?? 'http://localhost:8545'

  useEffect(() => {
    walletAddressRef.current = walletAddress
  }, [walletAddress])

  const refreshMockTick = useCallback(() => {
    const current = mockStateRef.current
    const updatedState: MockState = (() => {
      const mintedDelta = 40n * WAD + BigInt(Math.floor(Math.random() * 15)) * WAD
      const burnedDelta = 4n * WAD + BigInt(Math.floor(Math.random() * 6)) * WAD
      const subsidyDelta = 6n * WAD + BigInt(Math.floor(Math.random() * 10)) * WAD
      const newMinted = current.macro.totalMinted + mintedDelta
      const newBurned = current.macro.totalBurned + burnedDelta
      const newSupply = newMinted - newBurned
      const liquidate = Math.random() > 0.9
      const updatedAgents = current.agents.map((agent, index) => {
        if (liquidate && index === 2 && !agent.liquidated) {
          return {
            ...agent,
            liquidated: true,
            collateral: 0n,
            debt: 0n,
            creditLimit: 0n,
            status: 'liquidated' as const,
          }
        }
        if (!agent.liquidated && index === 0) {
          return {
            ...agent,
            debt: agent.debt > 0n ? agent.debt - 10n * WAD : 0n,
          }
        }
        return agent
      })
      const totalLiquidations = current.macro.totalLiquidations + (liquidate ? 1 : 0)
      const totalDebt = updatedAgents.reduce((acc, agent) => acc + agent.debt, 0n)
      const updatedRentals = current.rentals.map((rental) =>
        rental.status === 'active'
          ? { ...rental, status: 'completed' as const, subsidy: rental.subsidy + subsidyDelta }
          : rental,
      )
      const updatedListings = current.listings.map((listing) =>
        listing.id === 0 ? { ...listing, active: true } : listing,
      )
      return {
        ...current,
        listings: updatedListings,
        rentals: updatedRentals,
        agents: updatedAgents,
        providerEarnings: {
          base: current.providerEarnings.base + mintedDelta / 5n,
          subsidy: current.providerEarnings.subsidy + subsidyDelta,
        },
        macro: {
          totalMinted: newMinted,
          totalBurned: newBurned,
          totalSupply: newSupply,
          totalSubsidyMinted: current.macro.totalSubsidyMinted + subsidyDelta,
          totalAgents: current.macro.totalAgents,
          totalLiquidations,
          totalDebt,
          defaultRate: current.macro.totalAgents > 0 ? totalLiquidations / current.macro.totalAgents : 0,
        },
        supplyHistory: [...current.supplyHistory.slice(-11), newSupply],
        ccBalance: current.ccBalance + 100n * WAD,
      }
    })()
    mockStateRef.current = updatedState
    setWalletAddress(updatedState.walletAddress)
    setCcBalance(updatedState.ccBalance)
    setPaused(updatedState.paused)
    setListings(updatedState.listings)
    setRentals(updatedState.rentals)
    setAgents(updatedState.agents)
    setMacro(updatedState.macro)
    setSupplyHistory(updatedState.supplyHistory)
    setProviderEarnings(updatedState.providerEarnings)
  }, [])

  const refreshChain = useCallback(async () => {
    try {
      const macroResponse = await fetch(`${apiUrl}/macro`).then(async (response) => {
        if (!response.ok) {
          throw new Error('macro unavailable')
        }
        return response.json() as Promise<Record<string, unknown>>
      })

      const totalMinted = BigInt(String(macroResponse.totalMinted ?? 0))
      const totalBurned = BigInt(String(macroResponse.totalBurned ?? 0))
      const totalSupply = BigInt(String(macroResponse.totalSupply ?? 0))
      const totalSubsidyMinted = BigInt(String(macroResponse.totalSubsidyMinted ?? 0))
      const totalAgents = Number(macroResponse.totalAgents ?? 0)
      const totalLiquidations = Number(macroResponse.totalLiquidations ?? 0)
      const totalDebt = BigInt(String(macroResponse.totalDebt ?? 0))

      const agentRows = await Promise.all(
        agentAddresses.map(async (address) => {
          const response = await fetch(`${apiUrl}/agents/${address}`)
          if (!response.ok) {
            return null
          }
          const body = (await response.json()) as Record<string, unknown>
          return {
            address,
            collateral: BigInt(String(body.collateral ?? 0)),
            debt: BigInt(String(body.debt ?? 0)),
            creditLimit: BigInt(String(body.credit_limit ?? body.creditLimit ?? 0)),
            registered: body.registered === true,
            liquidated: body.liquidated === true,
            status: body.liquidated === true ? ('liquidated' as const) : ('healthy' as const),
          }
        }),
      )

      setMacro({
        totalMinted,
        totalBurned,
        totalSupply,
        totalSubsidyMinted,
        totalAgents,
        totalLiquidations,
        totalDebt,
        defaultRate: totalAgents > 0 ? totalLiquidations / totalAgents : 0,
      })
      setAgents(agentRows.filter((row): row is AgentRow => row !== null))
      setSupplyHistory((current) => (current.length > 0 ? [...current.slice(-11), totalSupply] : [totalSupply]))
      setConnectionStatus('connected')
    } catch {
      setConnectionStatus('error')
      return
    }

    const accountAddress = walletAddressRef.current
    if (!providerRef.current || !accountAddress) {
      return
    }

    try {
      const tokenAddress = import.meta.env.VITE_CC_ADDRESS ?? '0x5FbDB2315678afecb367f032d93F642f64180aa3'
      const balance = await new Contract(tokenAddress, computeCoinAbi, providerRef.current).balanceOf(accountAddress)
      setCcBalance(balance)
    } catch {
      // Best effort only; keep the previous balance if this fails.
    }
  }, [agentAddresses, apiUrl])

  useEffect(() => {
    if (mode === 'mock') {
      const interval = window.setInterval(refreshMockTick, 2500)
      return () => window.clearInterval(interval)
    }
    void (async () => {
      setConnectionStatus('connecting')
      try {
        providerRef.current = await createProvider(rpcUrl)
        const accounts = (await requestBrowserAccounts()) ?? [FALLBACK_ANVIL_ADDRESS]
        const address = isAddress(accounts[0]) ? accounts[0] : FALLBACK_ANVIL_ADDRESS
        setWalletAddress(address)
        await refreshChain()
      } catch {
        setConnectionStatus('error')
        setWalletAddress(FALLBACK_ANVIL_ADDRESS)
        setCcBalance(0n)
      }
    })()
    const interval = window.setInterval(() => {
      void refreshChain()
    }, 5000)
    return () => window.clearInterval(interval)
  }, [mode, refreshChain, refreshMockTick, rpcUrl])

  const connectWallet = useCallback(async () => {
    if (mode === 'mock') {
      setConnectionStatus('connected')
      return
    }
    try {
      setConnectionStatus('connecting')
      const accounts = (await requestBrowserAccounts()) ?? [FALLBACK_ANVIL_ADDRESS]
      const address = isAddress(accounts[0]) ? accounts[0] : FALLBACK_ANVIL_ADDRESS
      setWalletAddress(address)
      await refreshChain()
    } catch {
      setConnectionStatus('error')
    }
  }, [mode, refreshChain])

  const togglePause = useCallback(async () => {
    setPaused((value) => !value)
  }, [])

  const listGpu = useCallback((hardwareType: string, pricePerHourCc: bigint) => {
    const listing: Listing = {
      id: Date.now(),
      provider: walletAddress || FALLBACK_ANVIL_ADDRESS,
      hardwareType,
      pricePerHourCc,
      active: true,
    }
    setListings((current) => [listing, ...current])
  }, [walletAddress])

  const confirmRental = useCallback((rentalId: number) => {
    const target = rentals.find((rental) => rental.id === rentalId && rental.status === 'active')
    if (!target) {
      return
    }
    setRentals((current) =>
      current.map((rental) =>
        rental.id === rentalId && rental.status === 'active'
          ? { ...rental, status: 'completed' as const }
          : rental,
      ),
    )
    setProviderEarnings((earnings) => ({
      base: earnings.base + target.basePrice,
      subsidy: earnings.subsidy + target.subsidy,
    }))
    setMacro((currentMacro) => ({
      ...currentMacro,
      totalSubsidyMinted: currentMacro.totalSubsidyMinted + target.subsidy,
    }))
  }, [rentals])

  const withdrawFiat = useCallback((amount: bigint) => {
    setCcBalance((current) => (current > amount ? current - amount : 0n))
  }, [])

  const refresh = useCallback(async () => {
    if (mode === 'chain') {
      await refreshChain()
    } else {
      refreshMockTick()
    }
  }, [mode, refreshChain, refreshMockTick])

  const connectionLabel = useMemo(() => {
    if (mode === 'mock') {
      return 'Mock ledger active'
    }
    return connectionStatus === 'connected'
      ? 'Connected to anvil/backend'
      : connectionStatus === 'connecting'
        ? 'Connecting…'
        : connectionStatus === 'error'
          ? 'Connection fallback active'
          : 'Disconnected'
  }, [connectionStatus, mode])

  const value = useMemo<ProtocolContextValue>(
    () => ({
      mode,
      connectionStatus,
      walletAddress,
      ccBalance,
      paused,
      agents,
      listings,
      rentals,
      macro,
      supplyHistory,
      providerEarnings,
      conversionRateUsd: mode === 'mock' ? 3.25 : 3.15,
      connectWallet,
      togglePause,
      listGpu,
      confirmRental,
      withdrawFiat,
      refresh,
      connectionLabel,
    }),
    [
      agents,
      ccBalance,
      connectWallet,
      confirmRental,
      connectionLabel,
      connectionStatus,
      listGpu,
      listings,
      macro,
      mode,
      paused,
      providerEarnings,
      refresh,
      rentals,
      supplyHistory,
      togglePause,
      walletAddress,
      withdrawFiat,
    ],
  )

  return <ProtocolContext.Provider value={value}>{children}</ProtocolContext.Provider>
}

export function useProtocol(): ProtocolContextValue {
  const context = useContext(ProtocolContext)
  if (context === null) {
    throw new Error('useProtocol must be used within ProtocolProvider')
  }
  return context
}
