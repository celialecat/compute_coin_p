# ComputeCoin

ComputeCoin is a DePIN-style "central bank for compute" prototype split into three layers:

- `contracts/` — Foundry smart contracts and local deployment script
- `backend/` — FastAPI risk oracle, chain adapter, agent SDK, and simulation
- `frontend/` — React + TypeScript + Vite dashboard with mock and chain modes

The system models a compute economy with three linked pieces:

1. **Central bank monetary policy**
   - The `ComputeCoin` ERC-20 has owner-controlled mint and burn powers.
   - The bank can grant minter rights to the marketplace and credit protocol.
   - Macro metrics such as total minted, total burned, and circulating supply are exposed on-chain.

2. **Cheap compute with minted subsidy**
   - Providers list GPU capacity below fair market rate.
   - When a rental completes, the marketplace pays the provider the base escrow and mints a subsidy bonus for the difference between market rate and listed rate.
   - This means the provider receives fair-value economics while the agent sees subsidized pricing.

3. **Risk-priced agent credit**
   - Agents register, deposit collateral, and request credit lines.
   - The backend risk engine scores agent features and, if approved, authorizes the on-chain `AgentCreditProtocol` credit limit through the oracle account.
   - Borrowing mints CC against that line; repayment burns CC.
   - If an agent breaches the line or is otherwise liquidatable, the oracle can liquidate the position and seize collateral.

## Repository layout

```text
compute_coin/
  contracts/   Foundry project, tests, deployment script, vendored dependencies
  backend/     FastAPI oracle, risk model, chain helpers, agent/provider SDK, simulation
  frontend/    React dashboard with mock/chain protocol data modes
```

## Local quickstart

### 1) Install and run the contracts layer

Foundry is required. The repo expects `forge`, `cast`, and `anvil` to be available from Foundry.

```bash
cd contracts
forge build
forge test -vv
```

To deploy locally against Anvil:

```bash
anvil
```

In another terminal:

```bash
cd contracts
forge script script/Deploy.s.sol:DeployScript --broadcast --rpc-url http://127.0.0.1:8545
```

The deploy script writes the local addresses to `contracts/deployments/local.json`.

### 2) Run the FastAPI oracle backend

```bash
cd backend
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The backend exposes:

- `GET /health`
- `POST /agents/{address}/score`
- `POST /agents/{address}/credit-line`
- `GET /agents/{address}`
- `POST /agents/{address}/liquidate`
- `GET /macro`

The backend reads:

- `RPC_URL` for the JSON-RPC endpoint
- `ORACLE_PRIVATE_KEY` for the oracle signer
- `COMPUTE_COIN_DEPLOYMENT` for the deployment JSON path
- `COMPUTE_COIN_CONTRACTS_ROOT` for the contract artifact root
- `COMPUTE_COIN_API_HOST` and `COMPUTE_COIN_API_PORT` for the API bind address

Defaults are set for local Anvil runs.

### 3) Run the end-to-end simulation

The simulation checks for Anvil, deploys if needed, starts the oracle if needed, and runs two scenarios:

- **Scenario A**: credit approval, borrow, GPU rental, subsidy minting, and repayment
- **Scenario B**: borrowing to limit followed by liquidation

```bash
cd backend
. .venv/bin/activate
python simulation.py
```

The console output includes both scenarios and a summary block with debt, liquidation, and burn deltas.

### 4) Run the frontend dashboard

```bash
cd frontend
npm i
npm run dev
```

The frontend supports two modes selected by `VITE_DATA_MODE`:

- `mock` — default, fully in-memory, no backend or chain required
- `chain` — reads macro and agent state from the backend API and optionally connects to Anvil through ethers

Useful frontend env vars:

- `VITE_DATA_MODE=mock|chain`
- `VITE_API_URL=http://localhost:8000`
- `VITE_RPC_URL=http://localhost:8545`
- `VITE_CC_ADDRESS=0x...`
- `VITE_MARKETPLACE_ADDRESS=0x...`
- `VITE_CREDIT_ADDRESS=0x...`
- `VITE_AGENT_ADDRESSES=0x...,0x...,0x...`

In chain mode, the dashboard reads macro and agent state from the FastAPI backend and uses ethers to resolve the connected wallet balance against the local Anvil RPC when available.

## Contract API summary

### `ComputeCoin`

- ERC-20 with 18 decimals
- `setMinter(address,bool)`
- `mint(address,uint256)`
- `burn(address,uint256)`
- `totalMinted()`, `totalBurned()`

### `GPUComputeMarketplace`

- `setMarketRate(uint256)`
- `listCompute(string,uint256)`
- `deactivateListing(uint256)`
- `rentCompute(uint256,uint256)`
- `confirmCompletion(uint256)`
- `cancelRental(uint256)`
- `providerEarnings(address)`
- `totalSubsidyMinted()`

### `AgentCreditProtocol`

- `registerAgent()`
- `depositCollateral(uint256)`
- `withdrawCollateral(uint256)`
- `setCreditLimit(address,uint256)` only oracle
- `borrow(uint256)`
- `repay(uint256)`
- `isLiquidatable(address)`
- `liquidate(address)`
- getters for collateral, debt, credit limit, registration, liquidation, and totals

## Notes

- The backend and frontend both degrade gracefully when chain services are unavailable.
- The frontend default `mock` mode always works without Anvil or the backend.
- The repo intentionally vendors `contracts/lib/` so CI can build offline.
